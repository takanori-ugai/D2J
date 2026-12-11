package jp.live.ugai.d2j.attention

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test

class MultiHeadAttentionTest {
    @Test
    fun publishesAttentionWeightsOnlyAfterInference() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val attention = MultiHeadAttention(8, 2, 0f, false)
            val inputs =
                NDList(
                    manager.ones(Shape(2, 3, 4)),
                    manager.ones(Shape(2, 5, 6)),
                    manager.ones(Shape(2, 5, 7)),
                    manager.create(intArrayOf(2, 4)),
                )

            attention.initialize(manager, DataType.FLOAT32, *inputs.shapes)
            assertNull(attention.attention.attentionWeights)

            val output = attention.forward(ParameterStore(manager, false), inputs, false).head()
            assertEquals(Shape(2, 3, 8), output.shape)
            assertEquals(Shape(4, 3, 5), attention.attention.attentionWeights?.shape)
        }
    }
}
