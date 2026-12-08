package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.Model
import ai.djl.engine.Engine
import ai.djl.modality.nlp.DefaultVocabulary
import ai.djl.modality.nlp.Vocabulary
import ai.djl.modality.nlp.embedding.TrainableWordEmbedding
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.core.Linear
import ai.djl.nn.recurrent.GRU
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.Trainer
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.initializer.XavierInitializer
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import ai.djl.util.PairList
import jp.live.ugai.d2j.attention.AdditiveAttention
import jp.live.ugai.d2j.attention.AttentionDecoder
import jp.live.ugai.d2j.attention.Chap10Utils.bleu
import jp.live.ugai.d2j.lstm.EncoderDecoder
import jp.live.ugai.d2j.timemachine.Vocab
import jp.live.ugai.d2j.util.Accumulator
import jp.live.ugai.d2j.util.NMT
import jp.live.ugai.d2j.util.StopWatch
import jp.live.ugai.d2j.util.TrainingChapter9
import org.jetbrains.letsPlot.geom.geomBin2D
import org.jetbrains.letsPlot.ggsize
import org.jetbrains.letsPlot.letsPlot
import org.jetbrains.letsPlot.pos.positionIdentity
import org.jetbrains.letsPlot.scale.scaleFillGradient
import org.slf4j.LoggerFactory
import java.util.Locale

/**
 * Demonstrates sequence-to-sequence attention training and inference.
 */
fun main() {
    System.setProperty("org.slf4j.simpleLogger.showThreadName", "false")
    System.setProperty("org.slf4j.simpleLogger.showLogName", "true")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.pytorch", "WARN")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.mxnet", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.ndarray.index", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.tensorflow", "WARN")

    NDManager.newBaseManager().use { manager ->
        val vocabSize = 10
        val embedSize = 8
        val numHiddens = 16
        val numLayers = 2
        val encoder = Seq2SeqEncoder(vocabSize, embedSize, numHiddens, numLayers, 0f)
        val decoder = Seq2SeqAttentionDecoder(vocabSize.toLong(), embedSize, numHiddens, numLayers)
        val model = EncoderDecoder(encoder, decoder)
        val source = manager.zeros(Shape(4, 7), DataType.INT64)
        val target = manager.zeros(Shape(4, 7), DataType.INT64)
        val validLens = manager.create(intArrayOf(7, 6, 5, 4))
        val inputs = NDList(source, target, validLens)
        model.initialize(manager, DataType.FLOAT32, *inputs.shapes)
        val outputs = model.forward(ParameterStore(manager, false), inputs, false)
        println(outputs.shapes.contentToString())
    }
    runAttention()
}

private val logger = LoggerFactory.getLogger("Seq2SeqAttentionDecoder")

private fun runAttention() {
    val embedSize = 32
    val numHiddens = 32
    val numLayers = 2
    val batchSize = 64
    val numSteps = 10
    val numEpochs = Integer.getInteger("MAX_EPOCH", 3)
    val manager = NDManager.newBaseManager()

    val dropout = 0.2f
    val lr = 0.001f
    val device = manager.device

    val dataNMT = NMT.loadDataNMT(batchSize, numSteps, 600)
    val dataset: ArrayDataset = dataNMT.first
    val srcVocab: Vocab = dataNMT.second.first
    val tgtVocab: Vocab = dataNMT.second.second

    val encoder = Seq2SeqEncoder(srcVocab.length(), embedSize, numHiddens, numLayers, dropout)
    val decoder = Seq2SeqAttentionDecoder(tgtVocab.length().toLong(), embedSize, numHiddens, numLayers)

    val net = EncoderDecoder(encoder, decoder)

    fun trainSeq2Seq(
        net: EncoderDecoder,
        dataset: ArrayDataset,
        lr: Float,
        numEpochs: Int,
        tgtVocab: Vocab,
        device: Device,
    ) {
        val loss: Loss = MaskedSoftmaxCELoss()
        val lrt: Tracker = Tracker.fixed(lr)
        val adam: Optimizer = Optimizer.adam().optLearningRateTracker(lrt).build()
        val config: DefaultTrainingConfig =
            DefaultTrainingConfig(loss)
                .optOptimizer(adam) // Optimizer (loss function)
                .optInitializer(XavierInitializer(), "")
        val model: Model = Model.newInstance("")
        model.block = net
        val trainer: Trainer = model.newTrainer(config)
//    val animator = Animator()
        var watch: StopWatch
        var metric: Accumulator
        var lossValue = 0.0
        var speed = 0.0
        for (epoch in 1..numEpochs) {
            watch = StopWatch()
            metric = Accumulator(2) // Sum of training loss, no. of tokens
            // Iterate over dataset
            for (batch in dataset.getData(manager)) {
                val features: NDArray = batch.data.get(0)
                val lenX: NDArray = batch.data.get(1)
                val labels: NDArray = batch.labels.get(0)
                val lenY: NDArray = batch.labels.get(1)
                val bos: NDArray =
                    manager
                        .full(Shape(labels.shape[0]), tgtVocab.getIdx("<bos>"))
                        .reshape(-1, 1)
                val decInput: NDArray =
                    NDArrays.concat(
                        NDList(bos, labels.get(NDIndex(":, :-1"))),
                        1,
                    ) // Teacher forcing
                Engine.getInstance().newGradientCollector().use { gc ->
                    val yHat: NDArray =
                        net
                            .forward(
                                ParameterStore(manager, false),
                                NDList(features, decInput, lenX),
                                true,
                            ).get(0)
                    val l = loss.evaluate(NDList(labels, lenY), NDList(yHat))
                    gc.backward(l)
                    metric.add(floatArrayOf(l.sum().getFloat(), lenY.sum().getLong().toFloat()))
                }
                TrainingChapter9.gradClipping(net, 1, manager)
                // Update parameters
                trainer.step()
            }
            lossValue = metric.get(0).toDouble() / metric.get(1)
            speed = metric.get(1) / watch.stop()
            if ((epoch + 1) % 10 == 0) {
//            animator.add(epoch + 1, lossValue.toFloat(), "loss")
//            animator.show()
                println("${epoch + 1} : $lossValue")
            }
        }
        println("loss: %.3f, %.1f tokens/sec on %s%n".format(lossValue, speed, device.toString()))
    }
    trainSeq2Seq(net, dataset, lr, numEpochs, tgtVocab, device)

    fun predictSeq2Seq(
        net: EncoderDecoder,
        srcSentence: String,
        srcVocab: Vocab,
        tgtVocab: Vocab,
        numSteps: Int,
        saveAttentionWeights: Boolean,
    ): Pair<String, List<List<Pair<FloatArray, Shape>>>> {
        val srcTokens =
            srcVocab.getIdxs(srcSentence.lowercase(Locale.getDefault()).split(" ")) +
                listOf(srcVocab.getIdx("<eos>"))
        val encValidLen = manager.create(intArrayOf(minOf(srcTokens.size, numSteps)))
        val truncateSrcTokens = NMT.truncatePad(srcTokens, numSteps, srcVocab.getIdx("<pad>"))
        // Add the batch axis
        val encX = manager.create(truncateSrcTokens.toIntArray()).expandDims(0)
        val encOutputs = net.encoder.forward(ParameterStore(manager, false), NDList(encX, encValidLen), false)
        var decState = net.decoder.initState(encOutputs)
        // Add the batch axis
        var decX = manager.create(intArrayOf(tgtVocab.getIdx("<bos>"))).expandDims(0)
        val outputSeq: MutableList<Int> = mutableListOf()
        val attentionWeightSeq: MutableList<List<Pair<FloatArray, Shape>>> = mutableListOf()
        for (i in 0 until numSteps) {
            val output =
                net.decoder.forward(
                    ParameterStore(manager, false),
                    NDList(decX).addAll(decState),
                    false,
                )
            val decoderOutput = output[0]
            logger.debug("Decoder output: {}", decoderOutput)
            decState = output.subNDList(1)
            logger.debug("Decoder state: {}", decState)
            // We use the token with the highest prediction likelihood as the input
            // of the decoder at the next time step
            decX = decoderOutput.argMax(2)
            logger.debug("Decoder next input: {}", decX)
            val pred = decX.squeeze(0).getLong().toInt()
            // Save attention weights (to be covered later)
            if (saveAttentionWeights) {
                attentionWeightSeq.add((net.decoder as AttentionDecoder).attentionWeightArr)
            }
            // Once the end-of-sequence token is predicted, the generation of the
            // output sequence is complete
            if (pred == tgtVocab.getIdx("<eos>")) {
                break
            }
            outputSeq.add(pred)
        }
        val outputString: String = tgtVocab.toTokens(outputSeq).joinToString(separator = " ")
        return Pair(outputString, attentionWeightSeq)
    }

    val engs = arrayOf("go .", "i lost .", "he's calm .", "i'm home .")
    val fras = arrayOf("va !", "j'ai perdu .", "il est calme .", "je suis chez moi .")
    for (i in engs.indices) {
        val pair = predictSeq2Seq(net, engs[i], srcVocab, tgtVocab, numSteps, false)
        val translation: String = pair.first
        val attentionWeightSeq = pair.second
        println("%s => %s, bleu %.3f".format(engs[i], translation, bleu(translation, fras[i], 2)))
    }

    val pair = predictSeq2Seq(net, engs.last(), srcVocab, tgtVocab, numSteps, true)
    val attentions = pair.second
    val matrix = seq2SeqAttentionMatrix(manager, attentions.map { it.single() })
    println(matrix)
    val seriesX = mutableListOf<Long>()
    val seriesY = mutableListOf<Long>()
    val seriesW = mutableListOf<Float>()
    for (i in 0 until matrix.shape[0]) {
        val row = matrix.get(i)
        for (j in 0 until row.shape[0]) {
            seriesX.add(j)
            seriesY.add(i)
            seriesW.add(row.get(j).getFloat())
        }
    }
    val data = mapOf("x" to seriesX, "y" to seriesY)
    var plot = letsPlot(data)
    plot +=
        geomBin2D(drop = false, binWidth = Pair(1, 1), position = positionIdentity) {
            x = "x"
            y = "y"
            weight = seriesW
        }
    plot += scaleFillGradient(low = "blue", high = "red")
// plot += scaleFillContinuous("red", "green")
    plot + ggsize(700, 200)
}

internal fun seq2SeqAttentionMatrix(
    manager: NDManager,
    steps: List<Pair<FloatArray, Shape>>,
): NDArray {
    val rows = steps.map { (weights, shape) -> manager.create(weights, Shape(1, shape.lastDimension)) }
    return NDArrays.concat(NDList(rows), 0)
}

/**
 * Represents Seq2SeqAttentionDecoder.
 */
class Seq2SeqAttentionDecoder(
    private val vocabSize: Long,
    private val embedSize: Int,
    private val numHiddens: Int,
    private val numLayers: Int,
    dropout: Float = 0f,
) : AttentionDecoder() {
    private val attention = AdditiveAttention(numHiddens, dropout)

    private val embedding: TrainableWordEmbedding

    private val rnn =
        GRU
            .builder()
            .setNumLayers(numLayers)
            .setStateSize(numHiddens)
            .optReturnState(true)
            .optBatchFirst(false)
            .optDropRate(dropout)
            .build()

    private val linear = Linear.builder().setUnits(vocabSize).build()

    init {
        val list: List<String> = (0 until vocabSize).map { it.toString() }
        val vocab: Vocabulary = DefaultVocabulary(list)
        // Embedding layer
        embedding =
            TrainableWordEmbedding
                .builder()
                .optNumEmbeddings(vocabSize.toInt())
                .setEmbeddingSize(embedSize)
                .setVocabulary(vocab)
                .build()
        addChildBlock("embedding", embedding)
        addChildBlock("rnn", rnn)
        addChildBlock("attention", attention)
        addChildBlock("linear", linear)
    }

    /**
     * Executes initState.
     */
    override fun initState(encOutputs: NDList): NDList {
        val outputs = encOutputs[0]
        val hiddenState = encOutputs[1]
        val manager = encOutputs[0].manager
        val batchFirstOutputs = outputs.swapAxes(0, 1)
        val encValidLens =
            if (encOutputs.size >= 3) {
                encOutputs[2]
            } else {
                manager.create(LongArray(batchFirstOutputs.shape[0].toInt()) { batchFirstOutputs.shape[1] })
            }
        return NDList(batchFirstOutputs, hiddenState, encValidLens)
    }

    /**
     * Executes initializeChildBlocks.
     */
    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        embedding.initialize(manager, dataType, inputShapes[0])
        val encoderOutputs = inputShapes[1]
        val batchSize = inputShapes[0][0]
        val hidden = numHiddens.toLong()
        attention.initialize(manager, dataType, Shape(batchSize, 1, hidden), encoderOutputs)
        rnn.initialize(manager, dataType, Shape(1, batchSize, hidden + embedSize))
        linear.initialize(manager, dataType, Shape(batchSize, hidden))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> {
        val tokens = inputShapes[0]
        val encoderOutputs = inputShapes[1]
        val hidden = inputShapes.getOrNull(2) ?: Shape(numLayers.toLong(), tokens[0], numHiddens.toLong())
        val validLens = inputShapes.getOrNull(3) ?: Shape(tokens[0])
        return arrayOf(tokens.add(vocabSize), encoderOutputs, hidden, validLens)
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
        var outputs: NDArray? = null
        val encOutputs = inputs[1]
        var hiddenState: NDArray = inputs[2]
        val encValidLens = inputs[3]
        var input = inputs[0]
        // Embedding expects integer indices (int32/int64), not floats.
        input = input.toType(DataType.INT64, false)
//        # Shape of enc_outputs: (batch_size, num_steps, num_hiddens).
//        # Shape of hidden_state: (num_layers, batch_size, num_hiddens)
//        enc_outputs, hidden_state, enc_valid_lens = state
//        # Shape of the output X: (num_steps, batch_size, embed_size)
//        X = self.embedding(X).permute(1, 0, 2)
        // The output `embeddedInputs` shape: (`batchSize`(4), `numSteps`(7), `embedSize`(8))
        val embeddedInputs =
            embedding.forward(ps, NDList(input), training, params).head()
                .toType(hiddenState.dataType, false).swapAxes(0, 1)
        attentionWeightArr = mutableListOf()
        for (x in 0 until embeddedInputs.size(0)) {
            val query = hiddenState[-1].expandDims(1)
            val context = attention.forward(ps, NDList(query, encOutputs, encOutputs, encValidLens), training, params)
            val xArray = context[0].concat(embeddedInputs[x].expandDims(1), -1)
            val out = rnn.forward(ps, NDList(xArray.swapAxes(0, 1), hiddenState), training, params)
            hiddenState = out[1]
            outputs = if (outputs == null) out[0] else outputs.concat(out[0])
            attention.attentionWeights?.let { weights ->
                val snapshot =
                    if (weights.dataType == DataType.FLOAT32) {
                        weights.toFloatArray()
                    } else {
                        weights.toType(DataType.FLOAT32, false).use { it.toFloatArray() }
                    }
                attentionWeightArr.add(snapshot to weights.shape)
            }
        }
        val ret = linear.forward(ps, NDList(outputs), training)
        return NDList(ret[0].swapAxes(0, 1), encOutputs, hiddenState, encValidLens)
    }
}
