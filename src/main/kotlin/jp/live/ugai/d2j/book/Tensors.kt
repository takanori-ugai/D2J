package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDArrays
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import kotlin.math.pow

fun syntheticData(
    weights: NDArray,
    bias: Double,
    noise: Double,
    samples: Long,
): Pair<NDArray, NDArray> {
    require(weights.shape.dimension() == 1 && samples > 0 && noise >= 0.0)
    val manager = weights.manager
    val features = manager.randomNormal(0f, 1f, Shape(samples, weights.size()), weights.dataType)
    val error = manager.randomNormal(0f, 1f, Shape(samples, 1), weights.dataType).mul(noise)
    return features to features.matMul(weights.reshape(-1, 1)).add(bias).add(error)
}

/** Two-dimensional valid cross-correlation. Stacking the scalar results preserves autodiff. */
fun corr2d(
    input: NDArray,
    kernel: NDArray,
): NDArray {
    require(input.shape.dimension() == 2 && kernel.shape.dimension() == 2)
    val (height, width) = kernel.shape.shape
    val rows = input.shape[0] - height + 1
    val columns = input.shape[1] - width + 1
    require(height > 0 && width > 0 && rows > 0 && columns > 0)
    val cells = NDList()
    for (row in 0L until rows) {
        for (column in 0L until columns) {
            val patch = input.get(NDIndex("{}:{},{}:{}", row, row + height, column, column + width))
            cells.add(patch.mul(kernel).sum())
        }
    }
    return NDArrays.stack(cells).reshape(rows, columns)
}

/** True where a key is inside the valid prefix. Accepts a length per batch item or per query. */
fun paddingMask(
    validLengths: NDArray,
    keys: Int,
): NDArray {
    require(keys >= 0 && validLengths.shape.dimension() in 1..2)
    val lengths = if (validLengths.shape.dimension() == 1) validLengths.expandDims(1) else validLengths
    return validLengths.manager.arange(keys).lt(lengths.expandDims(-1))
}

/** Queries are aligned with the last positions of the key sequence. */
fun causalMask(
    manager: NDManager,
    queries: Int,
    keys: Int = queries,
): NDArray {
    require(queries >= 0 && keys >= 0)
    val query = manager.arange(queries).reshape(queries.toLong(), 1).add(keys - queries)
    return manager.arange(keys).lte(query)
}

/** Softmax along the last dimension. Fully masked rows receive zero weight. */
fun maskedSoftmax(
    logits: NDArray,
    mask: NDArray? = null,
): NDArray {
    if (mask == null) return logits.softmax(-1)
    val negativeInfinity = logits.manager.full(Shape(), Float.NEGATIVE_INFINITY, logits.dataType)
    val keep = mask.broadcast(logits.shape)
    keep.attach(logits.manager)
    val masked = NDArrays.where(keep, logits, negativeInfinity)
    val hasEntries =
        keep
            .toType(DataType.INT32, false)
            .sum(intArrayOf(-1), true)
            .gt(0)
            .broadcast(logits.shape)
    val safeLogits = NDArrays.where(hasEntries, masked, masked.zerosLike())
    val weights = safeLogits.softmax(-1)
    return NDArrays.where(keep, weights, weights.zerosLike())
}

/** Sine and cosine tables for rotary position encodings. The angles are computed in FP32. */
fun ropeTables(
    manager: NDManager,
    steps: Int,
    width: Int,
    offset: Int = 0,
    base: Double = 10_000.0,
    scale: NDArray? = null,
): Pair<NDArray, NDArray> {
    require(steps > 0 && width > 0 && width % 2 == 0 && base > 0 && base.isFinite())
    require(scale == null || scale.shape == Shape((width / 2).toLong()))
    val frequencies = manager.create(FloatArray(width / 2) { base.pow(-2.0 * it / width).toFloat() })
    val positions =
        manager
            .arange(steps)
            .toType(DataType.FLOAT32, false)
            .add(offset)
            .expandDims(-1)
    val theta = positions.mul(if (scale == null) frequencies else frequencies.mul(scale.toType(DataType.FLOAT32, false)))
    return theta.cos() to theta.sin()
}

fun sinusoidalEncoding(
    manager: NDManager,
    steps: Int,
    width: Int,
): NDArray {
    val (cosine, sine) = ropeTables(manager, steps, width)
    return NDArrays.stack(NDList(sine, cosine), -1).reshape(steps.toLong(), width.toLong())
}

/** Rotate consecutive feature pairs of a (..., steps, width) tensor. */
fun rope(
    input: NDArray,
    offset: Int = 0,
    base: Double = 10_000.0,
    scale: NDArray? = null,
    tables: Pair<NDArray, NDArray>? = null,
): NDArray {
    val shape = input.shape
    require(shape.dimension() >= 2)
    val width = Math.toIntExact(shape.lastDimension)
    require(width > 0 && width % 2 == 0)
    val length = Math.toIntExact(shape[shape.dimension() - 2])
    val (cosine, sine) = tables ?: ropeTables(input.manager, length, width, offset, base, scale)
    val tableShape = Shape(length.toLong(), (width / 2).toLong())
    require(cosine.shape == tableShape && sine.shape == tableShape)
    val cos = cosine.toType(input.dataType, false)
    val sin = sine.toType(input.dataType, false)
    val paired = input.reshape(shape.slice(0, shape.dimension() - 1).add((width / 2).toLong(), 2))
    val even = paired.get(NDIndex("...,0"))
    val odd = paired.get(NDIndex("...,1"))
    val real = even.mul(cos).sub(odd.mul(sin))
    val imaginary = even.mul(sin).add(odd.mul(cos))
    return NDArrays.stack(NDList(real, imaginary), -1).reshape(shape)
}
