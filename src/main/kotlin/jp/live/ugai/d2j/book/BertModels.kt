package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.SequentialBlock
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.LayerNorm
import ai.djl.nn.transformer.BertBlock
import ai.djl.training.ParameterStore
import ai.djl.util.PairList

fun bertEncoder(
    vocabulary: Int,
    width: Int,
    hidden: Int,
    heads: Int,
    layers: Int,
    length: Int,
): BertBlock =
    BertBlock
        .builder()
        .setTokenDictionarySize(vocabulary)
        .optTypeDictionarySize(2)
        .optEmbeddingSize(width)
        .optHiddenSize(hidden)
        .optAttentionHeadCount(heads)
        .optTransformerBlockCount(layers)
        .optMaxSequenceLength(length)
        .optHiddenDropoutProbability(0.2f)
        .build()

fun maskLanguageHead(
    width: Long,
    vocabulary: Long,
): SequentialBlock =
    SequentialBlock()
        .add(Linear.builder().setUnits(width).build())
        .add(Activation::relu)
        .add(LayerNorm.builder().axis(2).build())
        .add(Linear.builder().setUnits(vocabulary).build())

fun nextSentenceHead(width: Long): SequentialBlock =
    SequentialBlock()
        .add(Linear.builder().setUnits(width).build())
        .add(Activation::tanh)
        .add(Linear.builder().setUnits(2).build())

fun selectBertPositions(
    encoded: NDArray,
    positions: NDArray,
): NDArray = positions.oneHot(encoded.shape[1].toInt()).matMul(encoded)

fun classificationLoss(
    logits: NDArray,
    labels: NDArray,
): NDArray =
    logits
        .logSoftmax(-1)
        .mul(labels.oneHot(logits.shape.lastDimension.toInt()))
        .sum(intArrayOf(-1))
        .neg()

class BertForPretraining(
    private val vocabulary: Int,
    private val width: Int,
    hidden: Int,
    heads: Int,
    layers: Int,
    length: Int,
) : AbstractBlock(1) {
    val encoder = addChildBlock("encoder", bertEncoder(vocabulary, width, hidden, heads, layers, length))
    private val mlm = addChildBlock("mlm", maskLanguageHead(width.toLong(), vocabulary.toLong()))
    private val nsp = addChildBlock("nsp", nextSentenceHead(width.toLong()))

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        encoder.initialize(manager, dataType, inputShapes[0], inputShapes[1], inputShapes[2])
        mlm.initialize(manager, dataType, inputShapes[3].add(width.toLong()))
        nsp.initialize(manager, dataType, Shape(inputShapes[0][0], width.toLong()))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> =
        arrayOf(inputShapes[0].add(width.toLong()), inputShapes[3].add(vocabulary.toLong()), Shape(inputShapes[0][0], 2))

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList {
        val encodedResult = encoder.forward(store, NDList(inputs[0], inputs[1], inputs[2]), training)
        val encoded = encodedResult[0]
        val masked = selectBertPositions(encoded, inputs[3])
        val cls = encoded.get(NDIndex(":,0:1,:")).squeeze(1)
        return NDList(
            encoded,
            mlm.forward(store, NDList(masked), training).head(),
            nsp.forward(store, NDList(cls), training).head(),
        )
    }
}
