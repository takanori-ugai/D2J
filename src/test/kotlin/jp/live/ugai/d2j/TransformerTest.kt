package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.d2j.lstm.EncoderDecoder
import jp.live.ugai.d2j.timemachine.Vocab
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.exp

class TransformerTest {
    @Test
    fun decodingIsCausalAndMatchesCachedChunks() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val decoder = TransformerDecoder(8, 4, 8, 2, 2, 0f, manager)
            val source = manager.ones(Shape(1, 4, 4))
            val validLength = manager.create(intArrayOf(3))
            decoder.initialize(manager, DataType.FLOAT32, Shape(1, 3), source.shape, validLength.shape)
            val store = ParameterStore(manager, false)
            val initialState = decoder.initState(NDList(source, validLength))

            fun decode(
                state: NDList,
                vararg tokens: Int,
            ): NDList {
                val input = manager.create(tokens).expandDims(0)
                return decoder.forward(store, NDList(input).apply { addAll(state) }, false)
            }

            val full = decode(initialState, 1, 2, 3)
            val changedFuture = decode(initialState, 1, 2, 4)
            assertArrayEquals(
                full.head()["0, :2, :"].toFloatArray(),
                changedFuture.head()["0, :2, :"].toFloatArray(),
                1e-5f,
            )

            val first = decode(initialState, 1)
            val remaining = decode(first.subNDList(1), 2, 3)
            assertArrayEquals(full.head()["0, :1, :"].toFloatArray(), first.head().toFloatArray(), 1e-5f)
            assertArrayEquals(full.head()["0, 1:, :"].toFloatArray(), remaining.head().toFloatArray(), 1e-5f)
            for (layer in 0 until decoder.numBlks) {
                assertEquals(Shape(1, 1, 4), first[3 + layer].shape)
                assertEquals(Shape(1, 3, 4), remaining[3 + layer].shape)
            }
        }
    }

    @Test
    fun predictionReturnsAttentionWeightsWhenRequested() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val vocab = Vocab(listOf(listOf("go")), 1, listOf("<pad>", "<bos>", "<eos>"))
            val encoder = TransformerEncoder(vocab.length(), 4, 8, 2, 2, 0f, manager)
            val decoder = TransformerDecoder(vocab.length(), 4, 8, 2, 2, 0f, manager)
            val model = EncoderDecoder(encoder, decoder)
            model.initialize(manager, DataType.FLOAT32, Shape(1, 3), Shape(1, 3), Shape(1))

            val (_, weights) = predictSeq2Seq(model, "go", vocab, vocab, 3, true)
            assertEquals(
                listOf(Shape(2, 1, 1), Shape(2, 1, 1), Shape(2, 1, 3), Shape(2, 1, 3)),
                weights.take(4).map { it?.shape },
            )
            assertEquals(emptyList<Shape>(), predictSeq2Seq(model, "go", vocab, vocab, 3, false).second)
        }
    }

    @Test
    fun bleuHandlesShortAndEmptyPredictions() {
        assertEquals(1.0, bleu("go", "go", 2))
        assertEquals(exp(-0.5), bleu("a b", "a b c", 2), 1e-12)
        assertEquals(0.0, bleu("", "go", 2))
    }
}
