package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.index.NDIndex

/** Slice the time dimension of a batch-first tensor. */
fun timeRange(
    tensor: NDArray,
    start: Long,
    end: Long,
): NDArray = tensor.get(NDIndex(":,{}:{},...", start, end))

/** Inclusive associative prefix scan along axis 1. [combine] composes earlier and later elements in that order. */
fun associativeScan(
    elements: List<NDArray>,
    combine: (earlier: List<NDArray>, later: List<NDArray>) -> List<NDArray>,
): List<NDArray> {
    require(elements.isNotEmpty() && elements.all { it.shape.dimension() >= 2 })
    val time = elements.first().shape[1]
    require(elements.all { it.shape[1] == time })

    var values = elements
    var stride = 1L
    while (stride < time) {
        val earlier = values.map { timeRange(it, 0, time - stride) }
        val later = values.map { timeRange(it, stride, time) }
        val combined = combine(earlier, later)
        require(combined.size == values.size)
        values =
            values.zip(combined) { value, suffix ->
                NDArrays.concat(NDList(timeRange(value, 0, stride), suffix), 1)
            }
        stride *= 2
    }
    return values
}

/** All states of h[t] = decays[t] * h[t - 1] + writes[t]. Time is axis 1. */
fun linearScan(
    decays: NDArray,
    writes: NDArray,
    initial: NDArray? = null,
): NDArray {
    require(writes.shape.dimension() >= 2)
    val time = writes.shape[1]
    if (time == 0L) return writes
    val a = decays.broadcast(writes.shape)
    val b =
        if (initial == null) {
            writes
        } else {
            val first = timeRange(a, 0, 1).mul(initial.expandDims(1)).add(timeRange(writes, 0, 1))
            if (time == 1L) first else NDArrays.concat(NDList(first, timeRange(writes, 1, time)), 1)
        }

    return associativeScan(listOf(a, b)) { (earlierA, earlierB), (laterA, laterB) ->
        listOf(earlierA.mul(laterA), laterA.mul(earlierB).add(laterB))
    }[1]
}
