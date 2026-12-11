// Based on the Apache-2.0 licensed d2l/nnx_resnet.py.
// Copyright 2026 The Dive into Deep Learning authors.
package jp.live.ugai.d2j.book

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.nn.AbstractBlock
import ai.djl.nn.Activation
import ai.djl.nn.Block
import ai.djl.nn.Blocks
import ai.djl.nn.LambdaBlock
import ai.djl.nn.ParallelBlock
import ai.djl.nn.SequentialBlock
import ai.djl.nn.convolutional.Conv2d
import ai.djl.nn.core.Linear
import ai.djl.nn.norm.BatchNorm
import ai.djl.nn.pooling.Pool
import ai.djl.training.ParameterStore
import ai.djl.util.PairList
import com.google.gson.JsonParser
import java.net.URI
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING

/** ImageNet ResNet-50 with DJL's NCHW input layout. */
class ResNet50(
    private val classes: Long = 1000,
) : AbstractBlock(1) {
    private val checkpointLayers = linkedMapOf<String, Block>()
    private val extractor =
        addChildBlock(
            "extractor",
            SequentialBlock().apply {
                add(convNorm("resnet.embedder.embedder", 64, 7, stride = 2, padding = 3))
                add(Activation::relu)
                add(Pool.maxPool2dBlock(Shape(3, 3), Shape(2, 2), Shape(1, 1)))
                val depths = listOf(3, 4, 6, 3)
                for ((stage, depth) in depths.withIndex()) {
                    val width = 64 shl stage
                    for (unit in 0 until depth) {
                        val prefix = "resnet.encoder.stages.$stage.layers.$unit"
                        val stride = if (unit == 0 && stage > 0) 2L else 1L
                        val residual =
                            SequentialBlock()
                                .add(convNorm("$prefix.layer.0", width, 1))
                                .add(Activation::relu)
                                .add(convNorm("$prefix.layer.1", width, 3, stride, padding = 1))
                                .add(Activation::relu)
                                .add(convNorm("$prefix.layer.2", 4 * width, 1))
                        val skip =
                            if (unit == 0) {
                                convNorm("$prefix.shortcut", 4 * width, 1, stride)
                            } else {
                                LambdaBlock { it }
                            }
                        add(ParallelBlock({ parts -> NDList(parts[0].head().add(parts[1].head())) }, listOf(residual, skip)))
                        add(Activation::relu)
                    }
                }
            },
        )
    private val pool = addChildBlock("pool", SequentialBlock().add(Pool.globalAvgPool2dBlock()).add(Blocks.batchFlattenBlock()))
    private val classifier =
        addChildBlock("classifier", Linear.builder().setUnits(classes).build()).also {
            checkpointLayers["classifier.1"] = it
        }

    private fun convNorm(
        prefix: String,
        channels: Int,
        size: Long,
        stride: Long = 1,
        padding: Long = 0,
    ): Block {
        val conv =
            Conv2d
                .builder()
                .setFilters(channels)
                .setKernelShape(Shape(size, size))
                .optStride(Shape(stride, stride))
                .optPadding(Shape(padding, padding))
                .optBias(false)
                .build()
        val norm =
            BatchNorm
                .builder()
                .optEpsilon(1e-5f)
                .optMomentum(0.9f)
                .build()
        checkpointLayers["$prefix.convolution"] = conv
        checkpointLayers["$prefix.normalization"] = norm
        return SequentialBlock().add(conv).add(norm)
    }

    override fun initializeChildBlocks(
        manager: NDManager,
        dataType: DataType,
        vararg inputShapes: Shape,
    ) {
        val (batch, channels, height, width) = inputShapes.single().shape
        require(channels == 3L)
        extractor.initialize(manager, dataType, *inputShapes)
        pool.initialize(manager, dataType, Shape(batch, 2048, (height + 31) / 32, (width + 31) / 32))
        classifier.initialize(manager, dataType, Shape(batch, 2048))
    }

    override fun getOutputShapes(inputShapes: Array<Shape>): Array<Shape> = arrayOf(Shape(inputShapes.single()[0], classes))

    fun featureMap(
        input: NDArray,
        store: ParameterStore,
        training: Boolean = false,
    ): NDArray = extractor.forward(store, NDList(input), training).head()

    fun features(
        input: NDArray,
        store: ParameterStore,
        training: Boolean = false,
    ): NDArray = pool.forward(store, NDList(featureMap(input, store, training)), training).head()

    override fun forwardInternal(
        store: ParameterStore,
        inputs: NDList,
        training: Boolean,
        params: PairList<String, Any>?,
    ): NDList = classifier.forward(store, NDList(features(inputs.head(), store, training)), training)

    /** Load a Hugging Face ResNet checkpoint into an initialized network. */
    fun loadWeights(path: Path) {
        check(isInitialized) { "Initialize ResNet50 before loading weights" }
        val parameters =
            buildMap {
                for ((prefix, block) in checkpointLayers) {
                    for (entry in block.parameters) {
                        val field =
                            when (entry.key) {
                                "gamma" -> "weight"
                                "beta" -> "bias"
                                "runningMean" -> "running_mean"
                                "runningVar" -> "running_var"
                                else -> entry.key
                            }
                        put("$prefix.$field", entry.value.array)
                    }
                }
            }
        loadSafeTensors(path, parameters)
    }

    companion object {
        const val DEFAULT_REPO_ID = "microsoft/resnet-50"
        const val DEFAULT_REVISION = "34c2154c194f829b11125337b98c8f5f9965ff19"
        const val DEFAULT_FILENAME = "model.safetensors"

        fun fromPretrained(
            manager: NDManager,
            cache: Path,
            repoId: String = DEFAULT_REPO_ID,
            revision: String? = null,
            filename: String = DEFAULT_FILENAME,
        ): ResNet50 {
            val resolved = revision ?: DEFAULT_REVISION.also { require(repoId == DEFAULT_REPO_ID) }
            require(repoId.matches(Regex("[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")))
            require(resolved.matches(Regex("[a-fA-F0-9]{40}"))) { "An immutable commit hash is required" }
            require(filename.matches(Regex("[A-Za-z0-9_.-]+")) && filename !in setOf(".", ".."))
            val directory = Files.createDirectories(cache.resolve(repoId.replace('/', '_')).resolve(resolved))
            val checkpoint = directory.resolve(filename)
            return manager.newSubManager().use { loadingManager ->
                val model = ResNet50()
                if (Files.isRegularFile(checkpoint)) {
                    model.initialize(loadingManager, DataType.FLOAT32, Shape(1, 3, 224, 224))
                    model.loadWeights(checkpoint)
                } else {
                    val staged = Files.createTempFile(directory, ".resnet-", ".part")
                    try {
                        val connection = URI("https://huggingface.co/$repoId/resolve/$resolved/$filename").toURL().openConnection()
                        connection.connectTimeout = 20_000
                        connection.readTimeout = 60_000
                        connection.getInputStream().use { Files.copy(it, staged, REPLACE_EXISTING) }
                        model.initialize(loadingManager, DataType.FLOAT32, Shape(1, 3, 224, 224))
                        model.loadWeights(staged)
                        Files.move(staged, checkpoint, ATOMIC_MOVE, REPLACE_EXISTING)
                    } finally {
                        Files.deleteIfExists(staged)
                    }
                }
                model.parameters.values.forEach { it.array.attach(manager) }
                model
            }
        }
    }
}

private fun loadSafeTensors(
    path: Path,
    destination: Map<String, NDArray>,
) {
    FileChannel.open(path).use { channel ->
        require(channel.size() in 10..Int.MAX_VALUE.toLong()) { "Invalid checkpoint size" }
        val file = channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()).order(ByteOrder.LITTLE_ENDIAN)
        val length = file.long
        require(length in 2..minOf(1_000_000L, file.remaining().toLong())) { "Invalid checkpoint header" }
        val header = ByteArray(length.toInt()).also { file.get(it) }
        val entries = JsonParser.parseString(header.toString(Charsets.UTF_8)).asJsonObject
        val dataStart = file.position()
        val supplied =
            entries
                .keySet()
                .filterNot {
                    it == "__metadata__" || it.endsWith(".normalization.num_batches_tracked")
                }.toSet()
        require(supplied == destination.keys) {
            "Missing tensors: ${destination.keys - supplied}; unexpected tensors: ${supplied - destination.keys}"
        }
        val ranges =
            entries.keySet().filterNot { it == "__metadata__" }.associateWith { name ->
                val tensor = entries.getAsJsonObject(name)
                val shape = Shape(*tensor.getAsJsonArray("shape").map { it.asLong }.toLongArray())
                val output = destination[name]
                val bytes =
                    if (output == null) {
                        require(tensor["dtype"].asString == "I64" && shape == Shape()) { "$name must be an I64 scalar" }
                        8L
                    } else {
                        require(tensor["dtype"].asString == "F32" && output.dataType == DataType.FLOAT32) { "$name must use FP32" }
                        require(shape == output.shape) { "$name has shape $shape, expected ${output.shape}" }
                        4 * output.size()
                    }
                val offsets = tensor.getAsJsonArray("data_offsets")
                require(offsets.size() == 2) { "Invalid offsets for $name" }
                val start = offsets[0].asLong
                val end = offsets[1].asLong
                require(start in 0..end && end <= file.limit() - dataStart && end - start == bytes) {
                    "Invalid offsets for $name"
                }
                start.toInt() until end.toInt()
            }
        var cursor = 0
        for (range in ranges.values.sortedBy { it.first }) {
            require(range.first == cursor) { "Checkpoint contains overlapping ranges or gaps" }
            cursor = range.last + 1
        }
        require(cursor == file.limit() - dataStart) { "Checkpoint has trailing payload bytes" }
        for ((name, output) in destination) {
            val view = file.duplicate().order(ByteOrder.LITTLE_ENDIAN)
            view.position(dataStart + ranges.getValue(name).first)
            val values = FloatArray(output.size().toInt())
            view.asFloatBuffer().get(values)
            output.set(values)
        }
    }
}
