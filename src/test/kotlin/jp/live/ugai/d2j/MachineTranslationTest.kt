package jp.live.ugai.d2j

import ai.djl.Device
import ai.djl.ndarray.NDManager
import ai.djl.ndarray.types.Shape
import jp.live.ugai.d2j.attention.Chap10Utils
import jp.live.ugai.d2j.timemachine.Vocab
import jp.live.ugai.d2j.util.NMT
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.IOException
import java.nio.file.Path
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class MachineTranslationTest {
    @Test
    fun limitsAcceptedPairsAndNormalizesWhitespaceAndCase() {
        val locale = Locale.getDefault()
        val text =
            try {
                Locale.setDefault(Locale.forLanguageTag("tr-TR"))
                NMT.preprocessNMT("invalid\r\nI\u00a0  AM!\tOui.\r\n\tblank\r\nThird?\tTroisième\r\nLast\tDernier")
            } finally {
                Locale.setDefault(locale)
            }

        val (source, target) = NMT.tokenizeNMT(text, 2)
        assertEquals(listOf(listOf("i", "am", "!"), listOf("third", "?")), source)
        assertEquals(listOf(listOf("oui", "."), listOf("troisième")), target)
        assertEquals(emptyList<List<String>>() to emptyList<List<String>>(), NMT.tokenizeNMT(text, 0))
    }

    @Test
    fun keepsEosWhenBuildingTrainingAndPredictionInputs() {
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val lines = listOf(listOf("first", "second", "third"), listOf("first"))
            val vocab = Vocab(lines, 1, listOf("<pad>", "<bos>", "<eos>"))
            val (tokens, lengths) = NMT.buildArrayNMT(lines, vocab, 3, manager)
            val eos = vocab.getIdx("<eos>")

            assertArrayEquals(intArrayOf(vocab.getIdx("first"), vocab.getIdx("second"), eos), tokens.get(0).toIntArray())
            assertArrayEquals(intArrayOf(vocab.getIdx("first"), eos, vocab.getIdx("<pad>")), tokens.get(1).toIntArray())
            assertArrayEquals(longArrayOf(3, 2), lengths.toLongArray())
            val (prediction, length) = Chap10Utils.tokenizeAndPad(manager, " FIRST  SECOND THIRD ", vocab, 3)
            assertArrayEquals(tokens.get(0).toIntArray(), prediction.toIntArray())
            assertArrayEquals(longArrayOf(3), length.toLongArray())
            val (eosOnly, steps) = NMT.encodeSentence(lines[0], vocab, 1)
            assertEquals(listOf(eos) to 1, eosOnly to steps)
        }
    }

    @Test
    fun readsShortCorpusAndReportsMissingZipEntry(
        @TempDir directory: Path,
    ) {
        val archive = directory.resolve("translations.zip").toFile()
        ZipOutputStream(archive.outputStream()).use { zip ->
            zip.putNextEntry(ZipEntry("fra-eng/not-fra.txt"))
            zip.write("wrong entry".toByteArray())
        }
        val error = assertThrows(IOException::class.java) { NMT.readCorpus(archive) }
        assertTrue(error.message.orEmpty().contains("does not contain fra.txt"))

        ZipOutputStream(archive.outputStream()).use { zip ->
            zip.putNextEntry(ZipEntry("fra-eng/fra.txt"))
            zip.write("Hi!\tSalut !".toByteArray())
        }
        val text = NMT.preprocessNMT(NMT.readCorpus(archive))
        NDManager.newBaseManager(Device.cpu()).use { manager ->
            val (dataset, vocabs) = NMT.buildDatasetNMT(text, 2, 3, 600, manager)
            dataset.getData(manager).iterator().next().use { batch ->
                assertEquals(Shape(1, 3), batch.data[0].shape)
                assertEquals(vocabs.second.getIdx("<eos>"), batch.labels[0].getInt(0, 2))
            }
        }
    }
}
