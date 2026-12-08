package jp.live.ugai.d2j

import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.ParameterStore
import jp.live.ugai.d2j.attention.MultiHeadAttention

/**
 * Executes main.
 */
fun main() {
    NDManager.newBaseManager().use { manager ->
        val numHiddens = 100
        val numHeads = 5
        val attention = MultiHeadAttention(numHiddens, numHeads, 0.5f, false)

        val batchSize = 2
        val numQueries = 4
        val numKvpairs = 6
        val validLens = manager.create(floatArrayOf(3.0f, 2.0f))
        val queries = manager.ones(Shape(batchSize.toLong(), numQueries.toLong(), numHiddens.toLong()))
        val keyValues = manager.ones(Shape(batchSize.toLong(), numKvpairs.toLong(), numHiddens.toLong()))

        val ps = ParameterStore(manager, false)
        val input = NDList(queries, keyValues, keyValues, validLens)
        attention.initialize(
            manager,
            DataType.FLOAT32,
            input.shapes[0],
            input.shapes[1],
            input.shapes[2],
            input.shapes[3],
        )
        val result = attention.forward(ps, input, false)
        check(result.head().shape == queries.shape)
        println(result.head().shape)
    }
}
