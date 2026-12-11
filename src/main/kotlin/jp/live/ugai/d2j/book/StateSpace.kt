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
import ai.djl.nn.Parameter
import ai.djl.nn.convolutional.Conv1d
import ai.djl.nn.core.Linear
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.ConstantInitializer
import ai.djl.training.initializer.Initializer
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

class SelectiveState(
    private val width: Long,
    private val rank: Long,
    private val states: Long = 16,
    private val selective: Boolean = true,
    private val zeroOrder: Boolean = false,
) : AbstractBlock(1) {
    private fun parameter(
        name: String,
        shape: Shape,
        initializer: Initializer,
    ): Parameter =
        addParameter(
            Parameter
                .builder()
                .setName(name)
                .setType(Parameter.Type.WEIGHT)
                .optShape(shape)
                .optInitializer(initializer)
                .build(),
        )

    private fun dynamicsInitializer(value: (Int) -> Double): Initializer =
        Initializer { manager, shape, dataType ->
            manager.newSubManager().use { temporary ->
                val count = shape.size().toInt()
                val array =
                    if (dataType == DataType.FLOAT64) {
                        temporary.create(DoubleArray(count, value), shape)
                    } else {
                        temporary.create(FloatArray(count) { value(it).toFloat() }, shape).toType(dataType, false)
                    }
                temporary.ret(array)
            }
        }

    private val stepBias =
        Initializer { manager, shape, dataType ->
            val rng = Random(77)
            dynamicsInitializer {
                val dt = kotlin.math.exp(rng.nextDouble(ln(1e-3), ln(1e-1)))
                ln(Math.expm1(dt))
            }.initialize(manager, shape, dataType)
        }
    private val rates = parameter("logRate", Shape(width, states), dynamicsInitializer { ln(1.0 + it % states) })
    private val skip = parameter("skip", Shape(width), ConstantInitializer(1f))
    private val write = if (selective) null else parameter("write", Shape(width, states), ConstantInitializer(1f))
    private val read = if (selective) null else parameter("read", Shape(width, states), NormalInitializer(1f / sqrt(states.toFloat())))
    private val bias = if (selective) null else parameter("step", Shape(width), stepBias)
    private val reduced =
        if (selective) {
            addChildBlock(
                "reduce",
                Linear
                    .builder()
                    .setUnits(rank)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }
    private val step =
        if (selective) {
            val projection = Linear.builder().setUnits(width).build()
            val bound = 1f / sqrt(rank.toFloat())
            projection.setInitializer(
                Initializer { manager, shape, dataType -> manager.randomUniform(-bound, bound, shape, dataType) },
                "weight",
            )
            projection.setInitializer(stepBias, "bias")
            addChildBlock("stepProj", projection)
        } else {
            null
        }
    private val writeProj =
        if (selective) {
            addChildBlock(
                "writeProj",
                Linear
                    .builder()
                    .setUnits(states)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }
    private val readProj =
        if (selective) {
            addChildBlock(
                "readProj",
                Linear
                    .builder()
                    .setUnits(states)
                    .optBias(false)
                    .build(),
            )
        } else {
            null
        }

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        getOutputShapes(arrayOf(*inputShapes))
        if (selective) {
            reduced!!.initialize(manager, dataType, *inputShapes)
            val shape = inputShapes[0]
            step!!.initialize(manager, dataType, Shape(shape[0], shape[1], rank))
            writeProj!!.initialize(manager, dataType, *inputShapes)
            readProj!!.initialize(manager, dataType, *inputShapes)
        }
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val shape = inputShapes.single()
        require(shape.dimension() == 3 && shape[2] == width) { "Expected [batch, time, $width], got $shape" }
        return inputShapes
    }

    fun coefficients(
        x: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): kotlin.Pair<NDArray, NDArray> {
        fun run(
            block: Block,
            input: NDArray,
        ) = block.forward(store, NDList(input), training).head()

        fun value(p: Parameter) = store.getValue(p, x.device, training)
        getOutputShapes(arrayOf(x.shape))
        val zero = x.manager.zeros(Shape(), x.dataType)
        val dt = Activation.softPlus(if (selective) run(step!!, run(reduced!!, x)) else zero.add(value(bias!!))).expandDims(-1)
        val b = if (selective) run(writeProj!!, x).expandDims(-2) else value(write!!)
        val rate = zero.add(value(rates)).exp().neg()
        val logs = dt.mul(rate)
        val stepWeight =
            if (zeroOrder) {
                // Near zero, evaluate expm1(z) / z by its Taylor expansion, including its limit at zero.
                val small = logs.abs().lt(0.01)
                val z = NDArrays.where(small, logs, logs.zerosLike())
                val expandedRate = rate.broadcast(logs.shape)
                val safeRate = NDArrays.where(small, expandedRate.onesLike(), expandedRate)
                val ratio =
                    z
                        .mul(1.0 / 6.0)
                        .add(0.5)
                        .mul(z)
                        .add(1)
                NDArrays.where(small, dt.mul(ratio), logs.exp().sub(1).div(safeRate))
            } else {
                dt
            }
        val writes = x.expandDims(-1).mul(stepWeight).mul(b)
        return logs.broadcast(writes.shape) to writes
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val x = inputs.head()
        val (logs, writes) = coefficients(x, store, training)
        val states = linearScan(logs.exp(), writes)
        val c =
            if (selective) {
                readProj!!.forward(store, inputs, training).head().expandDims(-2)
            } else {
                store.getValue(read!!, x.device, training)
            }
        return NDList(states.mul(c).sum(intArrayOf(-1)).add(x.mul(store.getValue(skip, x.device, training))))
    }
}

class Mamba(
    private val width: Long,
    selective: Boolean = true,
) : AbstractBlock(1) {
    private val hidden = 2 * width
    private val input =
        addChildBlock(
            "input",
            Linear
                .builder()
                .setUnits(2 * hidden)
                .optBias(false)
                .build(),
        )
    private val convolution =
        addChildBlock(
            "conv",
            Conv1d
                .builder()
                .setFilters(hidden.toInt())
                .optGroups(hidden.toInt())
                .setKernelShape(Shape(4))
                .optPadding(Shape(3))
                .build(),
        )
    val ssm = addChildBlock("state", SelectiveState(hidden, (width + 15) / 16, selective = selective))
    private val output =
        addChildBlock(
            "output",
            Linear
                .builder()
                .setUnits(width)
                .optBias(false)
                .build(),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val (batch, time) = inputShapes[0].shape
        input.initialize(manager, dataType, *inputShapes)
        convolution.initialize(manager, dataType, Shape(batch, hidden, time))
        ssm.initialize(manager, dataType, Shape(batch, time, hidden))
        output.initialize(manager, dataType, Shape(batch, time, hidden))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val (batch, time) = inputShapes.single().shape
        return arrayOf(Shape(batch, time, width))
    }

    fun preState(
        x: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): kotlin.Pair<NDArray, NDArray> {
        val full = input.forward(store, NDList(x), training).head()
        val u = full.get(NDIndex(":,:,0:{}", hidden)).transpose(0, 2, 1)
        val smoothed =
            convolution
                .forward(store, NDList(u), training)
                .head()
                .get(NDIndex(":,:,0:{}", x.shape[1]))
                .transpose(0, 2, 1)
        val gate = full.get(NDIndex(":,:,{}:{}", hidden, 2 * hidden))
        return Activation.swish(smoothed, 1f) to gate
    }

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val (u, gate) = preState(inputs.head(), store, training)
        val y = ssm.forward(store, NDList(u), training).head().mul(Activation.swish(gate, 1f))
        return output.forward(store, NDList(y), training)
    }
}

fun scanAdjoint(
    decay: NDArray,
    hidden: NDArray,
    upstream: NDArray,
): kotlin.Pair<NDArray, NDArray> {
    val time = hidden.shape[1]
    val expanded = decay.broadcast(hidden.shape)
    val tail = timeRange(expanded, 0, 1).onesLike()
    val next = if (time == 1L) tail else NDArrays.concat(NDList(timeRange(expanded, 1, time), tail), 1)
    val gradient = linearScan(next.flip(1), upstream.flip(1)).flip(1)
    val zero = timeRange(hidden, 0, 1).zerosLike()
    val previous = if (time == 1L) zero else NDArrays.concat(NDList(zero, timeRange(hidden, 0, time - 1)), 1)
    val decayGradient = gradient.mul(previous)
    val leading = hidden.shape.dimension() - decay.shape.dimension()
    val broadcastAxes =
        hidden.shape.shape.indices.filter { axis ->
            axis < leading || (decay.shape[axis - leading] == 1L && hidden.shape[axis] != 1L)
        }
    val reduced = if (broadcastAxes.isEmpty()) decayGradient else decayGradient.sum(broadcastAxes.toIntArray(), true)
    return reduced.reshape(decay.shape) to gradient
}
