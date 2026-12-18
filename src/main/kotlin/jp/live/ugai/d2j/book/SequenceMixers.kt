package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.ndarray.types.SparseFormat
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Block
import ai.djl.nn.Parameter
import ai.djl.nn.SequentialBlock
import ai.djl.nn.convolutional.Conv1d
import ai.djl.nn.core.Embedding
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.LayerNorm
import ai.djl.nn.recurrent.GRU
import ai.djl.training.ParameterStore
import ai.djl.training.initializer.NormalInitializer
import ai.djl.util.PairList
import kotlin.math.sqrt

class MinGru(
    private val width: Long,
) : AbstractBlock(1) {
    val gate = addChildBlock("gate", Linear.builder().setUnits(width).build())
    private val candidate = addChildBlock("candidate", Linear.builder().setUnits(width).build())
    var resetEveryStep: Boolean = false

    fun coefficients(
        input: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): kotlin.Pair<NDArray, NDArray> {
        val decay = Activation.sigmoid(gate.forward(store, NDList(input), training).head())
        val proposed = candidate.forward(store, NDList(input), training).head().tanh()
        return decay to proposed.mul(decay.neg().add(1f))
    }

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        gate.initialize(manager, dataType, *inputShapes)
        candidate.initialize(manager, dataType, *inputShapes)
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = arrayOf(inputShapes[0].slice(0, 2).add(width))

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val (a, b) = coefficients(inputs.head(), store, training)
        return NDList(if (resetEveryStep) b else linearScan(a, b))
    }
}

fun gruMixer(width: Long): Block =
    GRU
        .builder()
        .setNumLayers(1)
        .setStateSize(width.toInt())
        .optBatchFirst(true)
        .optReturnState(false)
        .build()

class CausalAttentionMixer(
    private val width: Long,
    private val heads: Long,
    private val kernel: Int = 1,
) : AbstractBlock(1) {
    private val projection = addChildBlock("qkv", Linear.builder().setUnits(3 * width).build())
    private val causalConv =
        if (kernel == 1) {
            null
        } else {
            addChildBlock(
                "causalConv",
                Conv1d
                    .builder()
                    .setFilters((3 * width).toInt())
                    .setKernelShape(Shape(kernel.toLong()))
                    .optPadding(Shape(kernel.toLong() - 1))
                    .optGroups((3 * width).toInt())
                    .build(),
            )
        }
    private val output = addChildBlock("output", Linear.builder().setUnits(width).build())

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        projection.initialize(manager, dataType, *inputShapes)
        output.initialize(manager, dataType, *inputShapes)
        val shape = inputShapes[0]
        causalConv?.initialize(manager, dataType, Shape(shape[0], 3 * width, shape[1]))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = inputShapes

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val x = inputs.head()
        val b = x.shape[0]
        val t = x.shape[1]
        val d = width / heads
        val projected = projection.forward(store, inputs, training).head()
        val qkv =
            if (causalConv == null) {
                projected
            } else {
                causalConv
                    .forward(store, NDList(projected.transpose(0, 2, 1)), training)
                    .head()
                    .get(NDIndex(":,:,0:{}", t))
                    .transpose(0, 2, 1)
            }

        fun part(index: Long) =
            qkv
                .get(NDIndex(":,:,{}:{}", index * width, (index + 1) * width))
                .reshape(b, t, heads, d)
                .transpose(0, 2, 1, 3)
        val positions = x.manager.arange(t.toInt())
        val mask =
            positions
                .reshape(1, t)
                .gt(positions.reshape(t, 1))
                .toType(DataType.FLOAT32, false)
                .mul(-1e9f)
                .toType(x.dataType, false)
        val score = part(0).matMul(part(1).transpose(0, 1, 3, 2)).div(sqrt(d.toDouble())).add(mask)
        val y =
            score
                .softmax(-1)
                .matMul(part(2))
                .transpose(0, 2, 1, 3)
                .reshape(b, t, width)
        return output.forward(store, NDList(y), training)
    }
}

class MixerLanguageModel(
    private val width: Long,
    layers: List<Block>,
    private val vocabulary: Long = 256L,
) : AbstractBlock(1) {
    private val embedding =
        addParameter(
            Parameter
                .builder()
                .setName("embedding")
                .setType(Parameter.Type.WEIGHT)
                .optShape(Shape(vocabulary, width))
                .optInitializer(NormalInitializer(1f / sqrt(width.toFloat())))
                .build(),
        )
    val mixers = layers.mapIndexed { index, mixer -> addChildBlock("mixer$index", mixer) }
    private val norms = layers.mapIndexed { index, _ -> addChildBlock("norm$index", LayerNorm.builder().axis(2).build()) }
    private val mlps =
        layers.mapIndexed { index, _ ->
            addChildBlock(
                "mlp$index",
                SequentialBlock()
                    .add(LayerNorm.builder().axis(2).build())
                    .add(Linear.builder().setUnits(4 * width).build())
                    .add(Activation::gelu)
                    .add(Linear.builder().setUnits(width).build()),
            )
        }
    private val head =
        addChildBlock(
            "head",
            SequentialBlock()
                .add(LayerNorm.builder().axis(2).build())
                .add(Linear.builder().setUnits(vocabulary).build()),
        )

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val shape = inputShapes[0].add(width)
        for (block in mixers + norms + mlps + head) block.initialize(manager, dataType, shape)
    }

    override fun getOutputShapes(inputShapes: Array<Shape>) = arrayOf(inputShapes[0].add(vocabulary))

    private fun embeddings(
        x: NDArray,
        store: ParameterStore,
        training: Boolean,
    ): NDArray = Embedding.embedding(x, store.getValue(embedding, x.device, training), SparseFormat.DENSE).head()

    fun mixerInput(
        tokens: NDArray,
        store: ParameterStore,
        index: Int,
    ): NDArray {
        var y = embeddings(tokens, store, false)
        for (i in 0 until index) {
            val norm = norms[i].forward(store, NDList(y), false).head()
            y = y.add(mixers[i].forward(store, NDList(norm), false).head())
            y = y.add(mlps[i].forward(store, NDList(y), false).head())
        }
        return norms[index].forward(store, NDList(y), false).head()
    }

    fun firstInput(
        tokens: NDArray,
        store: ParameterStore,
    ): NDArray = mixerInput(tokens, store, 0)

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        var y = embeddings(inputs.head(), store, training)

        fun applied(
            block: Block,
            input: NDArray,
        ): NDArray = block.forward(store, NDList(input), training).head()
        for (index in mixers.indices) {
            y = y.add(applied(mixers[index], applied(norms[index], y)))
            y = y.add(applied(mlps[index], y))
        }
        return head.forward(store, NDList(y), training)
    }
}
