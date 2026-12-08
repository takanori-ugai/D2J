package jp.live.ugai.d2j

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.norm.Dropout
import ai.djl.training.ParameterStore
import ai.djl.util.PairList

/**
 * Adds sinusoidal position vectors to inputs shaped [batch, steps, hidden].
 */
class PositionalEncoding(
    numHiddens: Int,
    dropout: Float,
    maxLen: Int,
    manager: NDManager,
) : AbstractBlock() {
    private val dropout: Dropout

    /**
     * The posEncoding.
     */
    var posEncoding: NDArray

    init {
        this.dropout = Dropout.builder().optRate(dropout).build()
        addChildBlock("dropout", this.dropout)

        require(numHiddens > 0) { "The hidden dimension must be positive." }
        require(maxLen > 0) { "The maximum sequence length must be positive." }
        posEncoding = manager.zeros(Shape(1, maxLen.toLong(), numHiddens.toLong()))
        manager.newSubManager().use { sub ->
            val exponents = sub.arange(0, numHiddens, 2).div(numHiddens.toFloat())
            val positions = sub.arange(maxLen).reshape(-1, 1).div(sub.create(10000f).pow(exponents))
            posEncoding[NDIndex(":, :, 0::2")] = positions.sin()
            val cosineColumns = numHiddens / 2
            if (cosineColumns > 0) {
                posEncoding[NDIndex(":, :, 1::2")] = positions[":, :{}", cosineColumns].cos()
            }
        }
    }

    /**
     * Executes forwardInternal.
     */
    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList = forwardAt(parameterStore, inputs[0], 0, training, params)

    internal fun forwardAt(
        parameterStore: ParameterStore,
        input: NDArray,
        start: Long,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val shape = validateInputShape(input.shape)
        val steps = shape[1]
        val maxLength = posEncoding.shape[1]
        require(start in 0..(maxLength - steps)) {
            "A sequence of length $steps starting at $start exceeds the positional encoding length of $maxLength."
        }

        val encoded =
            posEncoding[":, {}:{}, :", start, start + steps].use { positions ->
                val onDevice = positions.toDevice(input.device, false)
                try {
                    if (input.dataType.isFloating && onDevice.dataType != input.dataType) {
                        onDevice.toType(input.dataType, false).use { input.add(it) }
                    } else {
                        input.add(onDevice)
                    }
                } finally {
                    if (onDevice !== positions) {
                        onDevice.close()
                    }
                }
            }
        return dropout.forward(parameterStore, NDList(encoded), training, params)
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = arrayOf(validateInputShape(inputShapes.single()))

    public override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        dropout.initialize(manager, dataType, validateInputShape(inputShapes.single()))
    }

    private fun validateInputShape(shape: Shape): Shape {
        val hidden = posEncoding.shape[2]
        require(shape.dimension() == 3 && shape[2] == hidden) {
            "PositionalEncoding expects [batch, steps, $hidden], but received $shape."
        }
        require(shape[1] <= posEncoding.shape[1]) {
            "Sequence length ${shape[1]} exceeds the positional encoding length of ${posEncoding.shape[1]}."
        }
        return shape
    }
}
