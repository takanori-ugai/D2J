package jp.live.ugai.d2j

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import kotlin.math.sqrt

class SequenceTest {
    @Test
    fun feedsPredictionsBackIntoTheWindowWithoutReusingHeldOutObservations() {
        val history = floatArrayOf(1f, 2f, 3f)
        val predictions = recursiveForecast(history, 4) { window -> window.first() + window.last() }

        assertArrayEquals(floatArrayOf(4f, 6f, 9f, 13f), predictions, 1e-6f)
        assertArrayEquals(floatArrayOf(1f, 2f, 3f), history, 1e-6f)
    }

    @Test
    fun calculatesRootMeanSquaredErrorAcrossTheHoldout() {
        val observed = floatArrayOf(1f, 2f, 3f)
        val predicted = floatArrayOf(2f, 2f, 1f)
        assertEquals(sqrt(5.0 / 3.0), forecastRmse(observed, predicted), 1e-12)
    }
}
