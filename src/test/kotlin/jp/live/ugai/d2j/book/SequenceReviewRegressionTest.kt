package jp.live.ugai.d2j.book

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.ln

class SequenceReviewRegressionTest {
    @Test
    fun preservesUnmatchedTokenizerText() {
        val tokenizer = BytePairTokenizer(Regex("[a-z]+"))
        val text = "  a b! 日本語"
        assertEquals(text, tokenizer.decode(tokenizer.encode(text)))
    }

    @Test
    fun masksMinimumHalfLogitsWithoutDilutingTheirProbability() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val logits = manager.full(Shape(2, 2), -65504f, DataType.FLOAT16)
            val mask = manager.create(intArrayOf(1, 0, 0, 0), Shape(2, 2)).eq(1)
            val actual = maskedSoftmax(logits, mask)
            assertEquals(DataType.FLOAT16, actual.dataType)
            assertArrayEquals(floatArrayOf(1f, 0f, 0f, 0f), actual.toType(DataType.FLOAT32, false).toFloatArray(), 0f)
        }
    }

    @Test
    fun initializesStateDynamicsInDoubleAndKeepsSmallRateWrites() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val state = SelectiveState(1, 1, states = 2, selective = false, zeroOrder = true)
            val shape = Shape(1, 2, 1)
            state.initialize(manager, DataType.FLOAT64, shape)
            val rates = state.parameters.get("logRate").array
            assertArrayEquals(doubleArrayOf(0.0, ln(2.0)), rates.toDoubleArray(), 1e-14)
            rates.set(doubleArrayOf(-40.0, -800.0))
            state.parameters
                .get("step")
                .array
                .set(doubleArrayOf(ln(Math.expm1(1.0))))
            state.initialize(manager, DataType.FLOAT64, shape)
            assertArrayEquals(doubleArrayOf(-40.0, -800.0), rates.toDoubleArray(), 0.0)
            manager.newSubManager().use { batch ->
                val x = batch.ones(shape, DataType.FLOAT64)
                val (decay, writes) = state.coefficients(x, ParameterStore(manager, false), false)
                assertEquals(batch, decay.manager)
                assertEquals(batch, writes.manager)
                assertArrayEquals(DoubleArray(4) { 1.0 }, writes.toDoubleArray(), 1e-14)
            }
            assertThrows(IllegalArgumentException::class.java) { state.getOutputShapes(arrayOf(Shape(1, 2, 2))) }
        }
    }

    @Test
    fun reducesScanGradientsAcrossBroadcastAxes() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val decay = manager.create(0.5f)
            val hidden = manager.ones(Shape(2, 3, 1))
            val (decayGradient, writeGradient) = scanAdjoint(decay, hidden, hidden)
            assertEquals(decay.shape, decayGradient.shape)
            assertEquals(5f, decayGradient.getFloat(), 1e-6f)
            assertArrayEquals(floatArrayOf(1.75f, 1.5f, 1f, 1.75f, 1.5f, 1f), writeGradient.toFloatArray(), 1e-6f)
        }
    }

    @Test
    fun nextSentencePredictionKeepsTheSingletonBatch() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val bert = BertForPretraining(10, 16, 32, 2, 1, 3)
            val inputs =
                NDList(
                    manager.create(longArrayOf(1, 2, 3), Shape(1, 3)),
                    manager.zeros(Shape(1, 3), DataType.INT64),
                    manager.ones(Shape(1, 3), DataType.INT64),
                    manager.create(longArrayOf(1), Shape(1, 1)),
                )
            bert.initialize(manager, DataType.FLOAT32, *inputs.shapes)
            assertEquals(Shape(1, 2), bert.forward(ParameterStore(manager, false), inputs, false)[2].shape)
        }
    }

    @Test
    fun halfPrecisionAttentionAndMultiChunkScanStayFinite() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val shape = Shape(1, 4, 2)
            val dtype = DataType.FLOAT16
            val input = manager.full(shape, 0.25f, dtype)
            val mixer = CausalAttentionMixer(2, 1)
            mixer.initialize(manager, dtype, shape)
            val attention = mixer.forward(ParameterStore(manager, false), NDList(input), false).head()
            assertTrue(attention.toType(DataType.FLOAT32, false).toFloatArray().all(Float::isFinite))

            val beta = manager.full(Shape(1, 4), 0.5f, dtype)
            val logDecay = manager.zeros(Shape(1, 4), dtype)
            val result = chunkedDelta(input, input, input, beta, logDecay, chunk = 2)
            assertEquals(dtype, result.dataType)
            assertEquals(shape, result.shape)
            assertTrue(result.toType(DataType.FLOAT32, false).toFloatArray().all(Float::isFinite))
        }
    }

    @Test
    fun mambaReportsProjectionWidthAndRetainsInitializedRates() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val mamba = Mamba(4)
            val shape = Shape(1, 2, 3)
            assertEquals(Shape(1, 2, 4), mamba.getOutputShapes(arrayOf(shape)).single())
            mamba.initialize(manager, DataType.FLOAT32, shape)
            val rates =
                mamba.ssm.parameters
                    .get("logRate")
                    .array
            assertArrayEquals(floatArrayOf(0f, ln(2f)), rates.toFloatArray().take(2).toFloatArray(), 1e-7f)
            rates.set(FloatArray(rates.size().toInt()) { -3f })
            mamba.initialize(manager, DataType.FLOAT32, shape)
            assertEquals(-3f, rates.toFloatArray().first())
        }
    }

    @Test
    fun solvesNearUnitDiscountAfterAggregatingRoundedProbabilities() {
        val discount = Math.nextDown(1.0)
        val outcomes = List(10) { Transition(0.1, 0, 1.0) } + Transition(2e-16, 0, 1.0)
        val mdp = TabularMdp.fromTransitions(listOf(listOf(outcomes)), discount)
        assertEquals(1.0 / (1.0 - discount), mdp.policyValue(arrayOf(doubleArrayOf(1.0))).single(), 2.0)
    }
}
