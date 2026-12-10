package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class SelfAttentionTest {
    @Test
    fun maskedTrainingUpdatesQueryAndKeyGradients() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val attention = SelfAttention(4, 2, 0f)
            val shape = Shape(2, 3, 3)
            val input =
                manager
                    .arange(18)
                    .toType(DataType.FLOAT32, false)
                    .reshape(shape)
                    .div(10)
            val validLens = manager.create(intArrayOf(2, 2))
            val store = ParameterStore(manager, false)
            attention.initialize(manager, DataType.FLOAT32, shape, validLens.shape)

            manager.engine.newGradientCollector().use { collector ->
                val output = attention.forward(store, NDList(input, validLens), true).head()
                collector.backward(output.sum())
            }

            val parameters = attention.parameters
            for (projection in listOf("W_q", "W_k")) {
                val parameter = parameters.keys().single { projection in it }
                val gradient = parameters[parameter].array.gradient
                assertTrue(gradient.abs().sum().getFloat() > 0f, "No gradient for $projection")
            }
        }
    }

    @Test
    fun reportsProjectedShapeAndRejectsMismatchedLengths() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val attention = SelfAttention(4, 1, 0f)
            val input = manager.ones(Shape(2, 3, 3))
            val store = ParameterStore(manager, false)
            val expected = Shape(2, 3, 4)
            attention.initialize(manager, DataType.FLOAT32, input.shape)

            for (lengths in NDList(manager.create(intArrayOf(2, 3)), manager.ones(Shape(2, 3)))) {
                assertEquals(expected, attention.getOutputShapes(arrayOf(input.shape, lengths.shape)).single())
                assertEquals(expected, attention.forward(store, NDList(input, lengths), false).head().shape)
            }

            for (lengths in NDList(manager.create(intArrayOf(1)), manager.ones(Shape(2, 1)))) {
                assertThrows(IllegalArgumentException::class.java) {
                    attention.getOutputShapes(arrayOf(input.shape, lengths.shape))
                }
                assertThrows(IllegalArgumentException::class.java) {
                    attention.forward(store, NDList(input, lengths), false)
                }
                assertThrows(IllegalArgumentException::class.java) {
                    SelfAttention(4, 1, 0f).initialize(manager, DataType.FLOAT32, input.shape, lengths.shape)
                }
            }
        }
    }
}
