package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.d2j.lstm.EncoderDecoder
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class Seq2SeqAttentionDecoderTest {
    @Test
    fun propagatesSourceLengthsAndReportsAllOutputShapes() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val decoder = Seq2SeqAttentionDecoder(8, 4, 4, 2)
            val model = EncoderDecoder(encoder, decoder)
            val source = manager.create(arrayOf(intArrayOf(1, 2, 3, 4), intArrayOf(2, 3, 4, 5)))
            val target = manager.create(arrayOf(intArrayOf(1, 2, 3), intArrayOf(2, 4, 5)))
            val lengths = manager.create(intArrayOf(2, 3))
            val inputs = NDList(source, target, lengths)
            val store = ParameterStore(manager, false)
            model.initialize(manager, DataType.FLOAT32, *inputs.shapes)

            val output = model.forward(store, inputs, false)
            assertEquals(Shape(2, 3, 8), output.head().shape)
            assertArrayEquals(output.shapes, model.getOutputShapes(inputs.shapes))
            assertArrayEquals(intArrayOf(2, 3), output[3].toIntArray())
            for ((weights, shape) in decoder.attentionWeightArr) {
                assertEquals(Shape(2, 1, 4), shape)
                assertEquals(0f, weights[2])
                assertEquals(0f, weights[3])
                assertEquals(0f, weights[7])
            }
            assertEquals(3, decoder.attentionWeightArr.size)

            val withoutLengths = NDList(source, target)
            val unmasked = model.forward(store, withoutLengths, false)
            assertArrayEquals(unmasked.shapes, model.getOutputShapes(withoutLengths.shapes))
            assertArrayEquals(longArrayOf(4, 4), unmasked[3].toLongArray())
        }
    }

    @Test
    fun decodesWithFloat64Parameters() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val decoder = Seq2SeqAttentionDecoder(8, 4, 4, 2)
            val model = EncoderDecoder(encoder, decoder)
            val source = manager.create(arrayOf(intArrayOf(1, 2, 3)))
            val target = manager.create(arrayOf(intArrayOf(1, 2)))
            val inputs = NDList(source, target, manager.create(intArrayOf(2)))
            model.initialize(manager, DataType.FLOAT64, *inputs.shapes)

            val output = model.forward(ParameterStore(manager, false), inputs, false)
            assertEquals(DataType.FLOAT64, output.head().dataType)
            assertEquals(2, decoder.attentionWeightArr.size)
        }
    }

    @Test
    fun buildsAttentionMatrixForTheNumberOfDecodedSteps() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val row = floatArrayOf(0.25f, 0.75f) to Shape(1, 1, 2)
            for (steps in listOf(1, 6)) {
                val matrix = seq2SeqAttentionMatrix(manager, List(steps) { row })
                assertEquals(Shape(steps.toLong(), 2), matrix.shape)
                assertArrayEquals(row.first, matrix.get((steps - 1).toLong()).toFloatArray(), 1e-6f)
            }
        }
    }
}
