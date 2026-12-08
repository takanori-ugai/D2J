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

class Seq2SeqDecoderTest {
    @Test
    fun keepsEncoderContextWhenDecodingInChunks() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val decoder = Seq2SeqDecoder(8, 4, 4, 2, 0f)
            val model = EncoderDecoder(encoder, decoder)
            val source = manager.create(arrayOf(intArrayOf(1, 5, 6), intArrayOf(3, 4, 6)))
            val target = manager.create(arrayOf(intArrayOf(1, 2, 3), intArrayOf(2, 4, 5)))
            val store = ParameterStore(manager, false)
            val inputs = NDList(source, target)
            model.initialize(manager, DataType.FLOAT32, *inputs.shapes)

            val full = model.forward(store, inputs, false)
            val encoderState = encoder.forward(store, NDList(source), false)
            val initialState = decoder.initState(encoderState)
            val prefix = decoder.forward(store, NDList(target[":, :1"]).apply { addAll(initialState) }, false)
            val suffix = decoder.forward(store, NDList(target[":, 1:"]).apply { addAll(prefix.subNDList(1)) }, false)

            assertArrayEquals(full.head()[":, :1, :"].toFloatArray(), prefix.head().toFloatArray(), 1e-6f)
            assertArrayEquals(full.head()[":, 1:, :"].toFloatArray(), suffix.head().toFloatArray(), 1e-6f)
            assertArrayEquals(full[1].toFloatArray(), suffix[1].toFloatArray(), 1e-6f)
            assertArrayEquals(initialState[1].toFloatArray(), suffix[2].toFloatArray(), 1e-6f)
            assertArrayEquals(full.shapes, model.getOutputShapes(inputs.shapes))
        }
    }

    @Test
    fun ignoresSourcePaddingInEveryRecurrentLayer() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val encoder = Seq2SeqEncoder(8, 4, 4, 2, 0f)
            val model = EncoderDecoder(encoder, Seq2SeqDecoder(8, 4, 4, 2, 0f))
            val source = manager.create(arrayOf(intArrayOf(1, 5, 6), intArrayOf(3, 4, 6), intArrayOf(1, 2, 3)))
            val changed = manager.create(arrayOf(intArrayOf(1, 5, 1), intArrayOf(3, 4, 6), intArrayOf(5, 4, 7)))
            val target = manager.create(arrayOf(intArrayOf(1, 2), intArrayOf(2, 4), intArrayOf(1, 2)))
            val lengths = manager.create(intArrayOf(2, 3, 0))
            val inputs = NDList(source, target, lengths)
            val store = ParameterStore(manager, false)
            model.initialize(manager, DataType.FLOAT32, *inputs.shapes)

            val result = model.forward(store, inputs, false)
            val withChangedPadding = model.forward(store, NDList(changed, target, lengths), false)
            assertArrayEquals(result.head().toFloatArray(), withChangedPadding.head().toFloatArray(), 1e-6f)
            assertArrayEquals(result.shapes, model.getOutputShapes(inputs.shapes))

            val state = encoder.forward(store, NDList(source, lengths), false)[1]
            val truncatedSource = source["0:1, :2"]
            val truncatedState = encoder.forward(store, NDList(truncatedSource), false)[1]
            assertArrayEquals(truncatedState.toFloatArray(), state[":, 0:1, :"].toFloatArray(), 1e-6f)
            assertEquals(Shape(2, 3, 4), state.shape)
            assertArrayEquals(FloatArray(8), state[":, 2, :"].toFloatArray(), 1e-6f)
        }
    }
}
