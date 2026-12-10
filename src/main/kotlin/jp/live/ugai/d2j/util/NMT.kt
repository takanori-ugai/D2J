package jp.live.ugai.d2j.util

import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.index.NDIndex
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.training.dataset.ArrayDataset
import ai.djl.training.util.DownloadUtils
import jp.live.ugai.d2j.timemachine.Vocab
import java.io.File
import java.io.IOException
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.zip.ZipFile

/**
 * Utilities for loading and preprocessing the English–French translation dataset.
 */
object NMT {
    /**
     * Downloads and reads the raw English–French dataset text.
     *
     * @return The raw dataset text.
     */
    fun readDataNMT(): String {
        val archive = File("fra-eng.zip")
        DownloadUtils.download("https://d2l-data.s3-accelerate.amazonaws.com/fra-eng.zip", archive.path)
        return readCorpus(archive)
    }

    internal fun readCorpus(archive: File): String =
        ZipFile(archive).use { zip ->
            val entry =
                zip.entries().asSequence().firstOrNull {
                    !it.isDirectory && it.name.substringAfterLast('/') == "fra.txt"
                } ?: throw IOException("Translation archive '${archive.path}' does not contain fra.txt.")
            zip.getInputStream(entry).bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
        }

    /**
     * Returns true when punctuation should be preceded by a space.
     *
     * @param currChar The current character being examined.
     * @param prevChar The previous character in the string.
     * @return True if a space should be inserted before the punctuation.
     */
    fun noSpace(
        currChar: Char,
        prevChar: Char,
    ): Boolean {
        // Preprocess the English-French dataset.
        return listOf(',', '.', '!', '?').contains(currChar) &&
            !prevChar.isWhitespace()
    }

    /**
     * Normalizes the raw text by lowercasing and spacing punctuation.
     *
     * @param rawText The raw dataset text.
     * @return The normalized text.
     */
    fun preprocessNMT(rawText: String): String {
        // Replace non-breaking space with space, and convert uppercase letters to
        // lowercase ones

        val text = rawText.replace('\u202f', ' ').replace('\u00a0', ' ').lowercase(Locale.ROOT)

        // Insert space between words and punctuation marks
        val out = StringBuilder()
        var currChar: Char
        for (i in 0 until text.length) {
            currChar = text[i]
            if (i > 0 && noSpace(currChar, text[i - 1])) {
                out.append(' ')
            }
            out.append(currChar)
        }
        return out.toString()
    }

    /**
     * Tokenizes the dataset into source/target sentence pairs.
     *
     * @param text The normalized dataset text.
     * @param numExamples The maximum number of examples to return, or null for all.
     * @return A pair of tokenized source and target sentence lists.
     */
    fun tokenizeNMT(
        text: String,
        numExamples: Int?,
    ): Pair<List<List<String>>, List<List<String>>> {
        require(numExamples == null || numExamples >= 0) { "numExamples must be nonnegative." }
        val source = mutableListOf<List<String>>()
        val target = mutableListOf<List<String>>()
        for (line in text.lineSequence()) {
            if (numExamples != null && source.size == numExamples) {
                break
            }
            val parts = line.split('\t', limit = 3)
            if (parts.size != 2 || parts.any { it.isBlank() }) {
                continue
            }
            source.add(tokenizeSentence(parts[0]))
            target.add(tokenizeSentence(parts[1]))
        }
        return source to target
    }

    private val whitespace = Regex("\\s+")

    internal fun tokenizeSentence(sentence: String): List<String> = sentence.trim().split(whitespace).filter { it.isNotEmpty() }

    internal fun encodeSentence(
        tokens: List<String>,
        vocab: Vocab,
        numSteps: Int,
    ): Pair<List<Int>, Int> {
        require(numSteps > 0) { "numSteps must leave room for <eos>." }
        val ids = vocab.getIdxs(tokens.take(numSteps - 1)) + vocab.getIdx("<eos>")
        return truncatePad(ids, numSteps, vocab.getIdx("<pad>")) to ids.size
    }

    /**
     * Truncates or pads a token id sequence to a fixed length.
     *
     * @param integerLine The token ids.
     * @param numSteps The target sequence length.
     * @param paddingToken The padding token id.
     * @return The resized sequence.
     */
    fun truncatePad(
        integerLine: List<Int>,
        numSteps: Int,
        paddingToken: Int,
    ): List<Int> {
        // Truncate or pad sequences
        val line = integerLine
        if (line.size > numSteps) {
            return line.subList(0, numSteps)
        }
        val paddingTokenArr = List<Int>(numSteps - line.size) { paddingToken } // Pad
        return line + paddingTokenArr
    }

    /**
     * Converts tokenized sentences into NDArray batches with valid-lengths.
     *
     * @param lines Tokenized sentences.
     * @param vocab Vocabulary used for token ids.
     * @param numSteps The fixed sequence length.
     * @return A pair of (padded token array, valid-length array).
     */
    fun buildArrayNMT(
        lines: List<List<String>>,
        vocab: Vocab,
        numSteps: Int,
        manager: NDManager = NDManager.newBaseManager(),
    ): Pair<NDArray, NDArray> {
        require(numSteps > 0) { "numSteps must leave room for <eos>." }
        val array = manager.create(Shape(lines.size.toLong(), numSteps.toLong()), DataType.INT32)
        val lengths = LongArray(lines.size)
        for ((row, tokens) in lines.withIndex()) {
            val (ids, length) = encodeSentence(tokens, vocab, numSteps)
            manager.create(ids.toIntArray()).use { rowArray ->
                array.set(NDIndex("{}:", row), rowArray)
            }
            lengths[row] = length.toLong()
        }
        return array to manager.create(lengths)
    }

    /**
     * Loads the translation dataset as a batched ArrayDataset and vocabularies.
     *
     * @param batchSize The batch size.
     * @param numSteps The fixed sequence length.
     * @param numExamples The number of examples to load.
     * @return The dataset and the source/target vocabularies.
     */
    fun loadDataNMT(
        batchSize: Int,
        numSteps: Int,
        numExamples: Int,
        manager: NDManager = NDManager.newBaseManager(),
    ): Pair<ArrayDataset, Pair<Vocab, Vocab>> = buildDatasetNMT(preprocessNMT(readDataNMT()), batchSize, numSteps, numExamples, manager)

    internal fun buildDatasetNMT(
        text: String,
        batchSize: Int,
        numSteps: Int,
        numExamples: Int,
        manager: NDManager,
    ): Pair<ArrayDataset, Pair<Vocab, Vocab>> {
        val (source, target) = tokenizeNMT(text, numExamples)
        require(source.isNotEmpty()) { "No valid translation pairs were selected." }
        val srcVocab =
            Vocab(source, 2, listOf("<pad>", "<bos>", "<eos>"))
        val tgtVocab = Vocab(target, 2, listOf("<pad>", "<bos>", "<eos>"))

        val (srcArr, srcValidLen) = buildArrayNMT(source, srcVocab, numSteps, manager)
        val (tgtArr, tgtValidLen) = buildArrayNMT(target, tgtVocab, numSteps, manager)
        val dataset =
            ArrayDataset
                .Builder()
                .setData(srcArr, srcValidLen)
                .optLabels(tgtArr, tgtValidLen)
                .setSampling(batchSize, true)
                .build()

        return Pair(dataset, Pair(srcVocab, tgtVocab))
    }
}
