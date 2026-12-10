package jp.live.ugai.d2j

import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.Vocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.recurrent.GRU
import ai.djl.training.ParameterStore
import ai.djl.util.PairList
import jp.live.ugai.d2j.lstm.Encoder

/**
 * The RNN encoder for sequence-to-sequence learning.
 *
 * @property vocabSize The size of the vocabulary.
 * @property embedSize The size of the embedding.
 * @property numHiddens The number of hidden units.
 * @property numLayers The number of layers.
 * @property dropout The dropout rate.
 */
class Seq2SeqEncoder(
    vocabSize: Int,
    embedSize: Int,
    private val numHiddens: Int,
    private val numLayers: Int,
    dropout: Float,
) : Encoder() {
    private val embedding: TrainableWordEmbedding
    private val rnn: GRU

    init {
        val list: List<String> = (0 until vocabSize).map { it.toString() }
        val vocab: Vocabulary = DefaultVocabulary(list)
        // Embedding layer
        embedding =
            TrainableWordEmbedding
                .builder()
                .optNumEmbeddings(vocabSize)
                .setEmbeddingSize(embedSize)
                .setVocabulary(vocab)
                .build()
        addChildBlock("embedding", embedding)
        rnn =
            GRU
                .builder()
                .setNumLayers(numLayers)
                .setStateSize(numHiddens)
                .optReturnState(true)
                .optBatchFirst(false)
                .optDropRate(dropout)
                .build()
        addChildBlock("rnn", rnn)
    }

    /**
     * Initializes the embedding layer and GRU with appropriate input shapes.
     */
    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val tokens = validateInputShapes(inputShapes)
        embedding.initialize(manager, dataType, tokens)
        val embedded = embedding.getOutputShapes(arrayOf(tokens)).single()
        rnn.initialize(manager, dataType, Shape(tokens[1], tokens[0], embedded.lastDimension))
    }

    /**
     * Executes forwardInternal.
     */
    override fun forwardInternal(
        ps: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        require(inputs.size in 1..2) { "Seq2SeqEncoder expects token IDs and optional valid lengths." }
        val tokens = inputs.head()
        val validLens = inputs.getOrNull(1)
        validateShapes(tokens.shape, validLens?.shape)
        val lengths = validLens?.let { readValidLengths(it, tokens.shape[1]) }

        val indices = asIntegerTensor(tokens, "Token IDs")
        val embedded =
            try {
                embedding.forward(ps, NDList(indices), training, params).head()
            } finally {
                if (indices !== tokens) {
                    indices.close()
                }
            }
        val recurrentType =
            rnn.parameters
                .valueAt(0)
                .array.dataType
        val recurrentInput = embedded.swapAxes(0, 1).toType(recurrentType, false)
        val stateShape = Shape(numLayers.toLong(), recurrentInput.shape[1], numHiddens.toLong())
        val initialState = recurrentInput.manager.zeros(stateShape, recurrentType)
        return if (validLens == null || lengths == null) {
            rnn.forward(ps, NDList(recurrentInput, initialState), training, params)
        } else {
            forwardWithValidLengths(ps, recurrentInput, initialState, validLens, lengths, training, params)
        }
    }

    private fun forwardWithValidLengths(
        ps: ParameterStore,
        input: NDArray,
        initialState: NDArray,
        validLens: NDArray,
        lengths: LongArray,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val steps = input.shape[0]
        val batch = input.shape[1]
        if (lengths.all { it == steps }) {
            return rnn.forward(ps, NDList(input, initialState), training, params).apply { add(validLens) }
        }

        // Within each segment, the set of sequences that still have valid tokens is constant.
        val boundaries = lengths.filter { it in 1 until steps }.distinct().sorted() + steps
        val sequence = NDList()
        var state = initialState
        var start = 0L
        for (end in boundaries) {
            val active = validLens.gte(end).reshape(1, batch, 1).toType(input.dataType, false)
            val inactive = active.eq(0).toType(input.dataType, false)
            val output = rnn.forward(ps, NDList(input["{}:{}, :, :", start, end], state), training, params)
            sequence.add(output[0].mul(active))
            state = output[1].mul(active).add(state.mul(inactive))
            start = end
        }
        return NDList(NDArrays.concat(sequence, 0), state, validLens)
    }

    /**
     * Returns encoder output and state shapes for decoder initialization.
     */
    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val input = validateInputShapes(inputShapes)
        val batch = input[0]
        val steps = input[1]
        val outputs = Shape(steps, batch, numHiddens.toLong())
        val state = Shape(numLayers.toLong(), batch, numHiddens.toLong())
        val validLens = inputShapes.getOrNull(1)
        return if (validLens == null) arrayOf(outputs, state) else arrayOf(outputs, state, validLens)
    }

    private fun validateInputShapes(inputShapes: Array<out Shape>): Shape {
        require(inputShapes.size in 1..2) { "Seq2SeqEncoder expects token IDs and optional valid lengths." }
        return inputShapes[0].also { validateShapes(it, inputShapes.getOrNull(1)) }
    }

    private fun validateShapes(
        tokens: Shape,
        validLens: Shape?,
    ) {
        require(tokens.dimension() == 2 && tokens[0] > 0 && tokens[1] > 0) {
            "Seq2SeqEncoder expects a nonempty [batch, steps] token tensor, but received $tokens."
        }
        require(validLens == null || validLens == Shape(tokens[0])) {
            "Seq2SeqEncoder expects valid lengths shaped ${Shape(tokens[0])}, but received $validLens."
        }
    }

    private fun readValidLengths(
        validLens: NDArray,
        steps: Long,
    ): LongArray {
        val integers = asIntegerTensor(validLens, "Valid lengths")
        val lengths =
            try {
                integers.toLongArray()
            } finally {
                if (integers !== validLens) {
                    integers.close()
                }
            }
        require(lengths.all { it in 0..steps }) { "Valid lengths must be between 0 and $steps." }
        return lengths
    }

    private fun asIntegerTensor(
        values: NDArray,
        name: String,
    ): NDArray {
        val dataType = values.dataType
        require(dataType.isInteger || dataType.isFloating) { "$name must contain integer values." }
        if (dataType == DataType.INT64) {
            return values
        }

        val integers = values.toType(DataType.INT64, false)
        if (dataType.isFloating) {
            val exact = values.eq(integers).use { matches -> matches.all().use { it.getBoolean() } }
            if (!exact) {
                integers.close()
                throw IllegalArgumentException("$name must contain integer values.")
            }
        }
        return integers
    }
}
