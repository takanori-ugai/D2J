package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin

class PositionalEncodingTest {
    @Test
    fun encodesOddAndEvenHiddenDimensionsAtAnOffset() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val store = ParameterStore(manager, false)
            for (hidden in listOf(1, 3, 4, 5)) {
                val shape = Shape(2, 2, hidden.toLong())
                val encoding = PositionalEncoding(hidden, 0f, 4, manager)
                encoding.initialize(manager, DataType.FLOAT32, shape)
                val input = manager.zeros(shape)
                val actual = encoding.forwardAt(store, input, 2, false, null).head()
                val expected =
                    FloatArray(2 * 2 * hidden) { index ->
                        val position = 2 + (index / hidden) % 2
                        val feature = index % hidden
                        val angle = position / 10000.0.pow(2.0 * (feature / 2) / hidden)
                        (if (feature % 2 == 0) sin(angle) else cos(angle)).toFloat()
                    }

                assertArrayEquals(expected, actual.toFloatArray(), 1e-6f)
                assertThrows(IllegalArgumentException::class.java) {
                    encoding.forwardAt(store, input, 3, false, null)
                }
            }
        }
    }

    @Test
    fun preservesShapeAndFloatingPointType() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val shape = Shape(2, 3, 4)
            val encoding = PositionalEncoding(4, 0f, 4, manager)
            val store = ParameterStore(manager, false)
            assertEquals(shape, encoding.getOutputShapes(arrayOf(shape)).single())

            val invalidShapes = listOf(Shape(2, 3), Shape(2, 3, 1), Shape(2, 5, 4))
            for (invalid in invalidShapes) {
                assertThrows(IllegalArgumentException::class.java) {
                    encoding.getOutputShapes(arrayOf(invalid))
                }
            }

            encoding.initialize(manager, DataType.FLOAT16, shape)
            val output = encoding.forward(store, NDList(manager.zeros(shape, DataType.FLOAT16)), false).head()
            assertEquals(shape, output.shape)
            assertEquals(DataType.FLOAT16, output.dataType)
            assertThrows(IllegalArgumentException::class.java) {
                encoding.forward(store, NDList(manager.zeros(Shape(2, 3, 1))), false)
            }
        }
    }
}
