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
import ai.djl.nn.core.Linear
import ai.djl.nn.recurrent.GRU
import ai.djl.training.ParameterStore
import ai.djl.util.PairList
import jp.live.ugai.d2j.lstm.Decoder

/**
 * Represents Seq2SeqDecoder.
 */
class Seq2SeqDecoder(
    private val vocabSize: Int,
    embedSize: Int,
    numHiddens: Int,
    numLayers: Int,
    dropout: Float,
) : Decoder() {
    private val embedding: TrainableWordEmbedding
    private val rnn: GRU
    private val dense: Linear

    /**
     * The attentionWeights.
     */
    public override var attentionWeights: NDArray? = null

    init {
        val list: List<String> = (0 until vocabSize).map { it.toString() }
        val vocab: Vocabulary = DefaultVocabulary(list)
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
        dense =
            Linear
                .builder()
                .setUnits(vocabSize.toLong())
                .build()
        addChildBlock("dense", dense)
    }

    /**
     * Initializes embedding, recurrent, and projection layers based on input shapes.
     */
    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        embedding.initialize(manager, dataType, inputShapes[0])
        val tokens = inputShapes[0]
        val embedded = embedding.getOutputShapes(arrayOf(tokens))[0]
        val context = inputShapes.getOrNull(2) ?: contextShape(inputShapes[1])
        val recurrentInput = Shape(tokens[1], tokens[0], embedded.lastDimension + context.lastDimension)
        rnn.initialize(manager, dataType, recurrentInput)
        dense.initialize(manager, dataType, rnn.getOutputShapes(arrayOf(recurrentInput))[0])
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val tokens = inputShapes[0]
        val state = inputShapes[1]
        val context = inputShapes.getOrNull(2) ?: contextShape(state)
        return arrayOf(tokens.add(vocabSize.toLong()), state, context)
    }

    private fun contextShape(state: Shape): Shape = Shape(state[1], state[2])

    /**
     * Initializes decoder state from encoder outputs.
     */
    override fun initState(encOutputs: NDList): NDList {
        val state = encOutputs[1]
        return NDList(state, state[-1])
    }

    /**
     * Concatenates the fixed encoder context to each token embedding.
     */
    override fun forwardInternal(
        parameterStore: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val tokens = inputs.head().toType(DataType.INT64, false)
        val state = inputs[1]
        val context = inputs.getOrNull(2) ?: state[-1]
        val embedded =
            embedding
                .forward(parameterStore, NDList(tokens), training, params)
                .head()
                .toType(state.dataType, false)
                .swapAxes(0, 1)
        val broadcastContext = context.broadcast(Shape(embedded.shape[0], context.shape[0], context.shape[1]))
        val recurrentInput = NDArrays.concat(NDList(embedded, broadcastContext), 2)
        val recurrentOutput = rnn.forward(parameterStore, NDList(recurrentInput, state), training, params)
        val logits = dense.forward(parameterStore, NDList(recurrentOutput.head()), training, params).head()
        return NDList(logits.swapAxes(0, 1), recurrentOutput[1], context)
    }
}
