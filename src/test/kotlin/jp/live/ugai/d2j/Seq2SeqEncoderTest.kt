package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.d2j.attention.Chap10Utils
import jp.live.ugai.d2j.timemachine.Vocab
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class Seq2SeqEncoderTest {
    @Test
    fun rejectsInvalidShapesDuringInitializationInferenceAndForward() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val tokens = manager.zeros(Shape(2, 3), DataType.INT32)
            val store = ParameterStore(manager, false)
            encoder.initialize(manager, DataType.FLOAT32, tokens.shape)

            val invalidInputs =
                listOf(
                    NDList(manager.zeros(Shape(2), DataType.INT32)),
                    NDList(tokens, manager.create(intArrayOf(1))),
                    NDList(tokens, manager.ones(Shape(2, 1))),
                )
            for (inputs in invalidInputs) {
                assertThrows(IllegalArgumentException::class.java) {
                    Seq2SeqEncoder(8, 4, 4, 2, 0f).initialize(manager, DataType.FLOAT32, *inputs.shapes)
                }
                assertThrows(IllegalArgumentException::class.java) { encoder.getOutputShapes(inputs.shapes) }
                assertThrows(IllegalArgumentException::class.java) { encoder.forward(store, inputs, false) }
            }
        }
    }

    @Test
    fun validatesIntegerValuesAndLengthBounds() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val tokens = manager.create(arrayOf(intArrayOf(1, 2, 3), intArrayOf(2, 3, 4)))
            val lengths = manager.create(intArrayOf(0, 3))
            val store = ParameterStore(manager, false)
            encoder.initialize(manager, DataType.FLOAT32, tokens.shape, lengths.shape)

            val expected = encoder.forward(store, NDList(tokens, lengths), false)
            val floatTokens = tokens.toType(DataType.FLOAT32, false)
            val floatLengths = lengths.toType(DataType.FLOAT32, false)
            val actual = encoder.forward(store, NDList(floatTokens, floatLengths), false)
            assertArrayEquals(expected.head().toFloatArray(), actual.head().toFloatArray(), 1e-6f)
            assertArrayEquals(expected[1].toFloatArray(), actual[1].toFloatArray(), 1e-6f)

            for (invalid in listOf(floatArrayOf(-1f, 3f), floatArrayOf(0f, 4f), floatArrayOf(1.5f, 2f), floatArrayOf(Float.NaN, 2f))) {
                assertThrows(IllegalArgumentException::class.java) {
                    encoder.forward(store, NDList(tokens, manager.create(invalid)), false)
                }
            }
            val fractionalTokens = floatTokens.add(0.25f)
            assertThrows(IllegalArgumentException::class.java) {
                encoder.forward(store, NDList(fractionalTokens, lengths), false)
            }
        }
    }

    @Test
    fun reportsTruncatedSourceLengthDuringTokenization() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val vocab = Vocab(listOf(listOf("a", "b", "c")), 1, listOf("<pad>", "<eos>"))
            val (tokens, length) = Chap10Utils.tokenizeAndPad(manager, "a b c", vocab, 2)
            assertEquals(Shape(1, 2), tokens.shape)
            assertArrayEquals(longArrayOf(2), length.toLongArray())
        }
    }
}
