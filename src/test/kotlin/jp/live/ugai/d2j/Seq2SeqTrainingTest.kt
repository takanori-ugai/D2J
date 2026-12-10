package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.Model
import ai.djl.ndarray.NDList
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import ai.djl.training.dataset.ArrayDataset
import jp.live.ugai.d2j.lstm.EncoderDecoder
import jp.live.ugai.d2j.timemachine.Vocab
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class Seq2SeqTrainingTest {
    private val vocab = Vocab(listOf(listOf("a", "b")), 1, listOf("<pad>", "<bos>", "<eos>"))

    @Test
    fun reportsLossPerValidTokenAndRetainsTrainedParameters() {
        Model.newInstance("training-test", Device.cpu()).use { model ->
            val manager = model.ndManager
            val net = newBlock()
            model.block = net
            val source = manager.create(arrayOf(intArrayOf(4, 3, 1), intArrayOf(5, 4, 3)))
            val target = manager.create(arrayOf(intArrayOf(5, 3, 1), intArrayOf(4, 5, 3)))
            val lengths = manager.create(intArrayOf(2, 3))
            val decoderInput = manager.create(arrayOf(intArrayOf(2, 5, 3), intArrayOf(2, 4, 5)))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(source, lengths)
                    .optLabels(target, lengths)
                    .setSampling(2, false)
                    .build()
            net.initialize(manager, DataType.FLOAT32, source.shape, target.shape, lengths.shape)
            val store = ParameterStore(manager, false)
            val inputs = NDList(source, decoderInput, lengths)
            val before = net.forward(store, inputs, false).head()
            val logProbs = before.logSoftmax(-1)
            val expectedLoss =
                -(
                    logProbs.getFloat(0, 0, 5) + logProbs.getFloat(0, 1, 3) +
                        logProbs.getFloat(1, 0, 4) + logProbs.getFloat(1, 1, 5) + logProbs.getFloat(1, 2, 3)
                ) / 5.0

            val reportedLoss = trainSeq2Seq(model, dataset, 0.001f, 1, vocab)
            assertEquals(expectedLoss, requireNotNull(reportedLoss), 1e-6)
            val after = net.forward(store, inputs, false).head()
            assertTrue(
                after
                    .sub(before)
                    .abs()
                    .max()
                    .getFloat() > 0f,
            )
        }
    }

    @Test
    fun skipsTrainingWhenAllTargetTokensAreMasked() {
        Model.newInstance("empty-target-training-test", Device.cpu()).use { model ->
            val manager = model.ndManager
            val net = newBlock()
            model.block = net
            val source = manager.create(arrayOf(intArrayOf(4, 3, 1)))
            val target = manager.create(arrayOf(intArrayOf(1, 1, 1)))
            val sourceLengths = manager.create(intArrayOf(2))
            val targetLengths = manager.create(intArrayOf(0))
            val dataset =
                ArrayDataset
                    .Builder()
                    .setData(source, sourceLengths)
                    .optLabels(target, targetLengths)
                    .setSampling(1, false)
                    .build()

            assertNull(trainSeq2Seq(model, dataset, 0.001f, 2, vocab))
            val inputs = NDList(source, target, sourceLengths)
            assertEquals(Shape(1, 3, 6), net.forward(ParameterStore(manager, false), inputs, false).head().shape)
        }
    }

    private fun newBlock(): EncoderDecoder =
        EncoderDecoder(
            Seq2SeqEncoder(vocab.length(), 4, 4, 2, 0f),
            Seq2SeqDecoder(vocab.length(), 4, 4, 2, 0f),
        )
}
