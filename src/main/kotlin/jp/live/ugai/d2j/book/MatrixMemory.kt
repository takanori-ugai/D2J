package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Block
import ai.djl.nn.convolutional.Conv1d
import ai.djl.nn.core.Linear
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.Initializer
import ai.djl.util.PairList
import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random

fun transposedLast(x: NDArray): NDArray {
    val rank = x.shape.dimension()
    val axes = IntArray(rank) { it }
    axes[rank - 2] = rank - 1
    axes[rank - 1] = rank - 2
    return x.transpose(*axes)
}

fun decayMask(logDecay: NDArray): NDArray {
    val cumulative = logDecay.cumSum(-1)
    val steps = logDecay.shape.lastDimension
    val positions = logDecay.manager.arange(steps.toInt())
    val future = positions.reshape(1, steps).gt(positions.reshape(steps, 1)).toType(logDecay.dataType, false)
    val logMask = cumulative.expandDims(-1).sub(cumulative.expandDims(-2))
    return logMask.sub(future.mul(1e8f)).exp()
}

fun unitLast(x: NDArray): NDArray {
    val inputs = if (x.dataType == DataType.FLOAT16) x.toType(DataType.FLOAT32, false) else x
    val norm =
        inputs
            .square()
            .sum(intArrayOf(-1), true)
            .maximum(1e-12f)
            .sqrt()
    return inputs.div(norm).toType(x.dataType, false)
}

fun chunkedMemory(
    query: NDArray,
    key: NDArray,
    value: NDArray,
    logDecay: NDArray,
    chunk: Int,
): NDArray {
    val batch = query.shape[0]
    val time = query.shape[1]
    require(time % chunk == 0L)
    val parts = time / chunk
    val size = chunk.toLong()
    val q = query.reshape(batch, parts, size, query.shape[2])
    val k = key.reshape(batch, parts, size, key.shape[2])
    val v = value.reshape(batch, parts, size, value.shape[2])
    val a = logDecay.reshape(batch, parts, size)
    val local = q.matMul(transposedLast(k)).mul(decayMask(a)).matMul(v)
    val cum = a.cumSum(-1).expandDims(-1)
    val last = cum.get(NDIndex(":,:,{}:{},:", size - 1, size))
    val writes = transposedLast(v).matMul(k.mul(last.sub(cum).exp()))
    val states = linearScan(last.exp(), writes)
    val zero = timeRange(states, 0, 1).zerosLike()
    val starting = if (parts == 1L) zero else NDArrays.concat(NDList(zero, timeRange(states, 0, parts - 1)), 1)
    return local.add(q.mul(cum.exp()).matMul(transposedLast(starting))).reshape(batch, time, value.shape[2])
}

fun toHeads(
    x: NDArray,
    heads: Long,
): NDArray =
    x
        .reshape(x.shape[0], x.shape[1], heads, x.shape[2] / heads)
        .transpose(0, 2, 1, 3)
        .reshape(x.shape[0] * heads, x.shape[1], x.shape[2] / heads)

fun fromHeads(
    x: NDArray,
    batch: Long,
    heads: Long,
): NDArray =
    x
        .reshape(batch, heads, x.shape[1], x.shape[2])
        .transpose(0, 2, 1, 3)
        .reshape(batch, x.shape[1], heads * x.shape[2])

class GatedMatrixAttention(
    private val width: Long,
    private val heads: Long,
    private val chunk: Int = 16,
    private val convolution: Int = 4,
    private val tauMin: Double = 4.0,
    private val tauMax: Double = 256.0,
    private val deltaScale: Float? = null,
) : AbstractBlock(1) {
    private val qkv =
        addChildBlock(
            "qkv",
            Linear
                .builder()
                .setUnits(3 * width)
                .optBias(false)
                .build(),
        )
    private val convLayer =
        addChildBlock(
            "conv",
            Conv1d
                .builder()
                .setFilters((3 * width).toInt())
                .setKernelShape(Shape(convolution.toLong()))
                .optPadding(Shape(convolution.toLong() - 1))
                .optGroups((3 * width).toInt())
                .build(),
        )
    private val decay = addChildBlock("decay", Linear.builder().setUnits(heads).build())
    private val beta = deltaScale?.let { addChildBlock("beta", Linear.builder().setUnits(heads).build()) }
    private val gate = addChildBlock("gate", Linear.builder().setUnits(width).build())
    private val output =
        addChildBlock(
            "output",
            Linear
                .builder()
                .setUnits(width)
                .optBias(false)
                .build(),
        )

    init {
        decay.setInitializer(
            Initializer { manager, shape, dtype ->
                val bias =
                    DoubleArray(heads.toInt()) { index ->
                        val tau = exp(ln(tauMin) + ln(tauMax / tauMin) * index / (heads - 1).coerceAtLeast(1))
                        -ln(Math.expm1(1 / tau))
                    }
                manager.newSubManager().use { temporary ->
                    temporary.ret(temporary.create(bias, shape).toType(dtype, false))
                }
            },
            "bias",
        )
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = inputShapes

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val (batch, time) = inputShapes[0].shape
        for (layer in listOf(qkv, decay, gate, output)) layer.initialize(manager, dataType, *inputShapes)
        beta?.initialize(manager, dataType, *inputShapes)
        convLayer.initialize(manager, dataType, Shape(batch, 3 * width, time))
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val x = inputs.head()
        val (batch, time) = x.shape.shape

        fun run(
            layer: Block,
            value: NDArray,
        ): NDArray = layer.forward(store, NDList(value), training).head()
        val projected = run(qkv, x).transpose(0, 2, 1)
        val all = Activation.swish(run(convLayer, projected).get(NDIndex(":,:,0:{}", time)).transpose(0, 2, 1), 1f)

        fun part(i: Long): NDArray = toHeads(all.get(NDIndex(":,:,{}:{}", i * width, (i + 1) * width)), heads)
        val logDecay =
            Activation
                .sigmoid(run(decay, x))
                .maximum(1e-7f)
                .log()
                .transpose(0, 2, 1)
                .reshape(batch * heads, time)
        val q = unitLast(part(0))
        val k = unitLast(part(1))
        val v = part(2)
        val read =
            if (beta == null) {
                chunkedMemory(q, k, v, logDecay, chunk)
            } else {
                val strength =
                    Activation
                        .sigmoid(run(beta, x))
                        .transpose(0, 2, 1)
                        .reshape(batch * heads, time)
                        .mul(deltaScale!!)
                chunkedDelta(q, k, v, strength, logDecay, chunk)
            }
        val norm =
            read.div(
                read
                    .square()
                    .mean(intArrayOf(-1), true)
                    .add(1e-6f)
                    .sqrt(),
            )
        val combined = fromHeads(norm, batch, heads).mul(Activation.swish(run(gate, x), 1f))
        return NDList(run(output, combined))
    }
}

data class RecallBatch(
    val tokens: NDArray,
    val targets: NDArray,
    val rebound: NDArray,
)

fun associativeRecall(
    random: Random,
    manager: NDManager,
    batch: Int,
    pairs: Int,
    steps: Int,
    keys: Int = 128,
    values: Int = 4,
    rebind: Int = 0,
    gap: Int? = null,
): RecallBatch {
    require(pairs <= keys && rebind in 0..pairs && steps >= 3 * pairs + 2 * rebind)
    require(gap == null || gap > 0) { "Rebinding gap must be positive" }
    val tokens = LongArray(batch * steps) { (values + keys).toLong() }
    val labels = LongArray(batch * pairs)
    val flags = LongArray(batch * pairs)
    for (row in 0 until batch) {
        val selected = (0 until keys).shuffled(random).take(pairs)
        val written =
            IntArray(pairs + rebind) { i ->
                if (i < pairs) random.nextInt(values) else 0
            }
        for (index in 0 until rebind) written[pairs + index] = (written[index] + random.nextInt(1, values)) % values
        val writes =
            if (gap == null) {
                val slot = (0 until pairs + rebind).shuffled(random).toMutableList()
                for (i in 0 until rebind) {
                    if (slot[i] > slot[pairs + i]) {
                        val tmp = slot[i]
                        slot[i] = slot[pairs + i]
                        slot[pairs + i] = tmp
                    }
                }
                slot.indices.sortedBy { slot[it] }
            } else {
                val first = (0 until pairs).shuffled(random)
                (0 until pairs + rebind).sortedBy { if (it < pairs) first[it].toDouble() else first[it - pairs].toDouble() + gap - 0.5 }
            }
        for ((slot, i) in writes.withIndex()) {
            tokens[row * steps + slot * 2] = (values + selected[if (i < pairs) i else i - pairs]).toLong()
            tokens[row * steps + slot * 2 + 1] = written[i].toLong()
        }
        for ((query, i) in (0 until pairs).shuffled(random).withIndex()) {
            tokens[row * steps + steps - pairs + query] = (values + selected[i]).toLong()
            labels[row * pairs + query] = written[if (i < rebind) pairs + i else i].toLong()
            flags[row * pairs + query] = if (i < rebind) 1L else 0L
        }
    }
    return RecallBatch(
        manager.create(tokens, Shape(batch.toLong(), steps.toLong())),
        manager.create(labels, Shape(batch.toLong(), pairs.toLong())),
        manager.create(flags, Shape(batch.toLong(), pairs.toLong())),
    )
}

fun forwardSubstitute(
    lower: NDArray,
    rhs: NDArray,
): NDArray {
    val size = rhs.shape[2]
    val rows = NDList()
    for (i in 0L until size) {
        val target = rhs.get(NDIndex(":,:,{}:{},:", i, i + 1))
        val solution =
            if (i == 0L) {
                target
            } else {
                val coeff = lower.get(NDIndex(":,:,{}:{},0:{}", i, i + 1, i))
                target.sub(coeff.matMul(NDArrays.concat(rows, 2)))
            }
        rows.add(solution)
    }
    return NDArrays.concat(rows, 2)
}

fun chunkDeltaWrites(
    keys: NDArray,
    values: NDArray,
    beta: NDArray,
    logDecay: NDArray,
): kotlin.Pair<NDArray, NDArray> {
    val size = logDecay.shape.lastDimension
    val position = logDecay.manager.arange(size.toInt())
    val past = position.reshape(1, size).lt(position.reshape(size, 1)).toType(logDecay.dataType, false)
    val scaled = beta.expandDims(-1)
    val lower =
        keys
            .matMul(transposedLast(keys))
            .mul(decayMask(logDecay))
            .mul(past)
            .mul(scaled)
    val gamma = logDecay.cumSum(-1).exp().expandDims(-1)
    return forwardSubstitute(lower, values.mul(scaled)) to forwardSubstitute(lower, keys.mul(scaled).mul(gamma))
}

fun matrixAffineScan(
    transitions: NDArray,
    writes: NDArray,
): NDArray {
    var a = transitions
    var b = writes
    val count = writes.shape[1]
    var offset = 1L
    while (offset < count) {
        val later = timeRange(a, offset, count)
        val earlierA = timeRange(a, 0, count - offset)
        val earlierB = timeRange(b, 0, count - offset)
        val laterB = timeRange(b, offset, count)
        a = NDArrays.concat(NDList(timeRange(a, 0, offset), earlierA.matMul(later)), 1)
        b = NDArrays.concat(NDList(timeRange(b, 0, offset), earlierB.matMul(later).add(laterB)), 1)
        offset *= 2
    }
    return b
}

fun chunkedDelta(
    query: NDArray,
    key: NDArray,
    value: NDArray,
    beta: NDArray,
    logDecay: NDArray,
    chunk: Int,
): NDArray {
    val batch = query.shape[0]
    val time = query.shape[1]
    require(time % chunk == 0L)
    val n = time / chunk
    val m = chunk.toLong()
    val q = query.reshape(batch, n, m, query.shape[2])
    val k = key.reshape(batch, n, m, key.shape[2])
    val v = value.reshape(batch, n, m, value.shape[2])
    val a = logDecay.reshape(batch, n, m)
    val (w, z) = chunkDeltaWrites(k, v, beta.reshape(batch, n, m), a)
    val cumulative = a.cumSum(-1).expandDims(-1)
    val end = cumulative.get(NDIndex(":,:,{}:{},:", m - 1, m))
    val ratio = end.sub(cumulative).exp()
    val features = key.shape[2].toInt()
    val identity = query.manager.eye(features, features, 0, key.dataType)
    val transition = end.exp().mul(identity).sub(transposedLast(z.mul(ratio)).matMul(k))
    val writes = transposedLast(w.mul(ratio)).matMul(k)
    val memory = matrixAffineScan(transition, writes)
    val zero = timeRange(memory, 0, 1).zerosLike()
    val starting = if (n == 1L) zero else NDArrays.concat(NDList(zero, timeRange(memory, 0, n - 1)), 1)
    val past = transposedLast(starting)
    val corrected = w.sub(z.matMul(past))
    return q
        .matMul(past)
        .mul(cumulative.exp())
        .add(q.matMul(transposedLast(k)).mul(decayMask(a)).matMul(corrected))
        .reshape(batch, time, value.shape[2])
}
