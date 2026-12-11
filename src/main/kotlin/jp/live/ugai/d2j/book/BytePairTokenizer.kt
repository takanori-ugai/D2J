package jp.live.ugai.d2j.book

import java.io.ByteArrayOutputStream

val gpt2Pattern = Regex("""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

class BytePairTokenizer(
    private val pattern: Regex? = null,
) {
    private val tokens = MutableList(256) { byteArrayOf(it.toByte()) }
    private var emittedSpecial = false
    val merges = linkedMapOf<Long, Int>()
    val vocabularySize: Int get() = tokens.size
    val pad: Int get() = specialId(0)
    val bos: Int get() = specialId(1)
    val eos: Int get() = specialId(2)

    private fun specialId(offset: Int): Int {
        emittedSpecial = true
        return vocabularySize + offset
    }

    private fun pair(
        left: Int,
        right: Int,
    ): Long = (left.toLong() shl 32) or right.toLong()

    private fun chunks(text: String): List<String> {
        val regex = pattern ?: return listOf(text)
        return buildList {
            var start = 0
            for (match in regex.findAll(text)) {
                if (start < match.range.first) add(text.substring(start, match.range.first))
                if (match.value.isNotEmpty()) add(match.value)
                start = match.range.last + 1
            }
            if (start < text.length) add(text.substring(start))
        }
    }

    private fun bytes(text: String): IntArray = text.toByteArray().map { it.toInt() and 255 }.toIntArray()

    fun merge(
        ids: IntArray,
        key: Long,
        replacement: Int,
    ): IntArray {
        val output = IntArray(ids.size)
        var read = 0
        var write = 0
        while (read < ids.size) {
            if (read + 1 < ids.size && pair(ids[read], ids[read + 1]) == key) {
                output[write++] = replacement
                read += 2
            } else {
                output[write++] = ids[read++]
            }
        }
        return output.copyOf(write)
    }

    fun train(
        text: String,
        size: Int,
    ) {
        require(merges.isEmpty() && size >= 256)
        check(!emittedSpecial) { "Training would invalidate previously emitted special token IDs" }
        val groups = chunks(text).groupingBy { it }.eachCount()
        val ids = groups.keys.map(::bytes).toMutableList()
        val frequencies = groups.values.toIntArray()
        while (tokens.size < size) {
            val counts = linkedMapOf<Long, Int>()
            for ((index, sequence) in ids.withIndex()) {
                for (i in 0 until sequence.lastIndex) {
                    val key = pair(sequence[i], sequence[i + 1])
                    counts[key] = counts.getOrDefault(key, 0) + frequencies[index]
                }
            }
            val best = counts.maxByOrNull { it.value }?.key ?: break
            val newId = tokens.size
            tokens.add(tokens[(best ushr 32).toInt()] + tokens[best.toInt()])
            merges[best] = newId
            for (index in ids.indices) ids[index] = merge(ids[index], best, newId)
        }
    }

    private fun encodeChunk(
        text: String,
        vocabularyLimit: Int,
    ): List<Int> {
        var sequence = bytes(text)
        while (sequence.size > 1) {
            var rank = vocabularyLimit
            var best = 0L
            for (i in 0 until sequence.lastIndex) {
                val key = pair(sequence[i], sequence[i + 1])
                val candidate = merges[key] ?: continue
                if (candidate < rank) {
                    rank = candidate
                    best = key
                }
            }
            if (rank == vocabularyLimit) break
            sequence = merge(sequence, best, rank)
        }
        return sequence.asList()
    }

    fun encode(
        text: String,
        allowSpecial: Boolean = false,
        vocabularyLimit: Int = vocabularySize,
    ): List<Int> {
        require(vocabularyLimit in 256..vocabularySize)
        if (!allowSpecial) return chunks(text).flatMap { encodeChunk(it, vocabularyLimit) }
        val result = mutableListOf<Int>()
        var start = 0
        for (match in Regex("<(?:pad|bos|eos)>").findAll(text)) {
            result.addAll(encode(text.substring(start, match.range.first), vocabularyLimit = vocabularyLimit))
            result.add(
                when (match.value) {
                    "<pad>" -> pad
                    "<bos>" -> bos
                    else -> eos
                },
            )
            start = match.range.last + 1
        }
        result.addAll(encode(text.substring(start), vocabularyLimit = vocabularyLimit))
        return result
    }

    fun decode(ids: List<Int>): String {
        val output = ByteArrayOutputStream()
        for (id in ids) {
            val value =
                when (id) {
                    vocabularySize -> "<pad>".toByteArray()
                    vocabularySize + 1 -> "<bos>".toByteArray()
                    vocabularySize + 2 -> "<eos>".toByteArray()
                    else -> tokens[id]
                }
            output.write(value)
        }
        return output.toByteArray().toString(Charsets.UTF_8)
    }
}
