package jp.live.ugai.d2j

import ai.djl.Model
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.DefaultTrainingConfig
import ai.djl.training.ParameterStore
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.initializer.XavierInitializer
import ai.djl.training.loss.Loss
import ai.djl.training.optimizer.Optimizer
import ai.djl.training.tracker.Tracker
import jp.live.ugai.d2j.attention.Chap10Utils.tokenizeAndPad
import jp.live.ugai.d2j.lstm.EncoderDecoder
import jp.live.ugai.d2j.timemachine.Vocab
import jp.live.ugai.d2j.util.NMT.loadDataNMT
import jp.live.ugai.d2j.util.StopWatch
import jp.live.ugai.d2j.util.TrainingChapter9

/**
 * Demonstrates sequence-to-sequence training and inference on a toy dataset.
 */
fun main() {
    System.setProperty("org.slf4j.simpleLogger.showThreadName", "false")
    System.setProperty("org.slf4j.simpleLogger.showLogName", "true")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.pytorch", "WARN")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.mxnet", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.ndarray.index", "ERROR")
    System.setProperty("org.slf4j.simpleLogger.log.ai.djl.tensorflow", "WARN")

    NDManager.newBaseManager().use { manager ->
        val ps = ParameterStore(manager, false)
        val encoder = Seq2SeqEncoder(10, 8, 16, 2, 0.0f)
        val sampleInput = manager.zeros(Shape(4, 7))
        encoder.initialize(manager, DataType.FLOAT32, sampleInput.shape)
        var outputState = encoder.forward(ps, NDList(sampleInput), false)
        var output = outputState.head()

        println(output.shape)

        var state = outputState.subNDList(1)
        println(state.size)
        println(state.head().shape)

        val decoder = Seq2SeqDecoder(10, 8, 16, 2, 0f)
        state = decoder.initState(outputState)
        val input = NDList(sampleInput).addAll(state)
        decoder.initialize(manager, DataType.FLOAT32, input.shapes[0], input.shapes[1])
        outputState = decoder.forward(ps, input, false)

        output = outputState.head()
        println(output.shape)

        state = outputState.subNDList(1)
        println(state.size)
        println(state.head().shape)

        val sampleMaskInput = manager.create(arrayOf(intArrayOf(1, 2, 3), intArrayOf(4, 5, 6)))
        println(sequenceMask(sampleMaskInput, manager.create(intArrayOf(1, 2))))

        val sampleMaskTensor = manager.ones(Shape(2, 3, 4))
        println(sequenceMask(sampleMaskTensor, manager.create(intArrayOf(1, 2)), -1f))

        val loss: Loss = MaskedSoftmaxCELoss()
        val labels =
            NDList(
                manager.create(
                    arrayOf(
                        intArrayOf(1, 2, 3, 4),
                        intArrayOf(2, 3, 4, 0),
                        intArrayOf(3, 4, 0, 0),
                    ),
                ),
            )
        labels.add(manager.create(intArrayOf(4, 2, 2)))
        val predictions = NDList(manager.ones(Shape(3, 4, 10)))
        println(loss.evaluate(labels, predictions))
    }

    val embedSize = 32
    val numHiddens = 32
    val numLayers = 2
    val batchSize = 64
    val numSteps = 10
    val numEpochs = Integer.getInteger("MAX_EPOCH", 100)

    val dropout = 0.1f
    val lr = 0.005f
    Model.newInstance("seq2seq").use { model ->
        val dataNMT = loadDataNMT(batchSize, numSteps, 600, model.ndManager)
        val dataset = dataNMT.first
        val (srcVocab, tgtVocab) = dataNMT.second
        val encoder = Seq2SeqEncoder(srcVocab.length(), embedSize, numHiddens, numLayers, dropout)
        val decoder = Seq2SeqDecoder(tgtVocab.length(), embedSize, numHiddens, numLayers, dropout)
        val net = EncoderDecoder(encoder, decoder)
        model.block = net
        trainSeq2Seq(model, dataset, lr, numEpochs, tgtVocab)

        val engs = arrayOf("go .", "i lost .", "he's calm .", "i'm home .")
        val fras = arrayOf("va !", "j'ai perdu .", "il est calme .", "je suis chez moi .")
        for (i in engs.indices) {
            val translation =
                model.ndManager.newSubManager().use { manager ->
                    predictSeq2SeqLocal(net, engs[i], srcVocab, tgtVocab, numSteps, manager)
                }
            println("%s => %s, bleu %.3f".format(engs[i], translation, bleu(translation, fras[i], 2)))
        }
    }
}

/**
 * Trains the caller-owned encoder-decoder model and returns the final epoch's loss per valid token.
 * Returns null when the final epoch has no valid target tokens.
 */
fun trainSeq2Seq(
    model: Model,
    dataset: ArrayDataset,
    lr: Float,
    numEpochs: Int,
    tgtVocab: Vocab,
): Double? {
    val net = model.block as EncoderDecoder
    val device = model.ndManager.device
    val loss = MaskedSoftmaxCELoss()
    val optimizer = Optimizer.adam().optLearningRateTracker(Tracker.fixed(lr)).build()
    val config =
        DefaultTrainingConfig(loss)
            .optOptimizer(optimizer)
            .optInitializer(XavierInitializer(), "")
            .optDevices(arrayOf(device))

    var epochLoss: Double? = null
    model.newTrainer(config).use { trainer ->
        var initialized = false
        for (epoch in 1..numEpochs) {
            val watch = StopWatch()
            var totalLoss = 0.0
            var totalTokens = 0L
            for (batch in trainer.iterateDataset(dataset)) {
                batch.use batchScope@{
                    val source = batch.data[0]
                    val sourceLengths = batch.data[1]
                    val target = batch.labels[0]
                    val targetLengths = batch.labels[1]
                    if (!initialized) {
                        trainer.initialize(source.shape, target.shape, sourceLengths.shape)
                        initialized = true
                    }
                    val tokens = targetLengths.sum().use { it.getLong() }
                    if (tokens == 0L) {
                        return@batchScope
                    }

                    val manager = batch.manager
                    val bos = manager.full(Shape(target.shape[0], 1), tgtVocab.getIdx("<bos>"))
                    val decoderInput = NDArrays.concat(NDList(bos, target[NDIndex(":, :-1")]), 1)
                    trainer.newGradientCollector().use { collector ->
                        val logits = trainer.forward(NDList(source, decoderInput, sourceLengths)).head()
                        loss.evaluate(NDList(target, targetLengths), NDList(logits)).use { batchLoss ->
                            collector.backward(batchLoss)
                            // The loss averages each sequence over its padded width.
                            totalLoss += batchLoss.sum().use { it.getFloat().toDouble() } * target.shape[1]
                        }
                    }
                    totalTokens += tokens
                    TrainingChapter9.gradClipping(net, 1, manager)
                    trainer.step()
                }
            }
            val elapsed = watch.stop()
            epochLoss = if (totalTokens > 0) totalLoss / totalTokens else null
            if (epochLoss == null) {
                println("Epoch $epoch skipped because there were no valid target tokens.")
            } else {
                println("Epoch %d loss: %.3f, %.1f tokens/sec on %s".format(epoch, epochLoss, totalTokens / elapsed, device))
            }
        }
    }
    return epochLoss
}

private fun predictSeq2SeqLocal(
    net: EncoderDecoder,
    srcSentence: String,
    srcVocab: Vocab,
    tgtVocab: Vocab,
    numSteps: Int,
    manager: NDManager,
): String {
    val (source, validLength) = tokenizeAndPad(manager, srcSentence, srcVocab, numSteps)
    val store = ParameterStore(manager, false)
    val encOutputs = net.encoder.forward(store, NDList(source, validLength), false)
    var state = net.decoder.initState(encOutputs)
    var token = manager.create(intArrayOf(tgtVocab.getIdx("<bos>"))).expandDims(0)
    val output = mutableListOf<Int>()
    for (step in 0 until numSteps) {
        val decoded = net.decoder.forward(store, NDList(token).apply { addAll(state) }, false)
        state = decoded.subNDList(1)
        token = decoded.head().argMax(2)
        val prediction = token.squeeze(0).getLong().toInt()
        if (prediction == tgtVocab.getIdx("<eos>")) {
            break
        }
        output.add(prediction)
    }
    return tgtVocab.toTokens(output).joinToString(" ")
}
