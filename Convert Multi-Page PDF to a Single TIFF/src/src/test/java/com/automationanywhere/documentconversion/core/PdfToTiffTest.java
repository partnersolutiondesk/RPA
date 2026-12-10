package com.automationanywhere.documentconversion.core;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.stream.Stream;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.plugins.tiff.TIFFDirectory;
import javax.imageio.stream.FileImageInputStream;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import static com.automationanywhere.documentconversion.core.ConversionOptions.Color.*;
import static com.automationanywhere.documentconversion.core.ConversionOptions.Compression.*;
import static org.junit.jupiter.api.Assertions.*;

class PdfToTiffTest {
    @TempDir Path directory;
    private final PdfToTiff converter = new PdfToTiff();

    private static ConversionOptions defaults() {
        return new ConversionOptions(150, RGB, LZW, null, false, true);
    }

    private Path fixture(int pages) throws IOException {
        return PdfFixture.write(directory.resolve("input.pdf"), pages, true, null, true);
    }

    private PdfToTiff.Result convert(Path pdf, Path tiff, ConversionOptions options, String password) {
        return converter.convert(pdf.toString(), tiff.toString(), options, password);
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 10, 100})
    void producesExactlyOneFileWithOrderedFrames(int count) throws Exception {
        Path target = directory.resolve("invoice.tiff");
        PdfToTiff.Result result = convert(fixture(count), target, defaults(), "");
        assertEquals(count, result.pages);
        assertEquals(target, result.path);
        assertEquals(Files.size(target), result.bytes);
        try (Stream<Path> files = Files.list(directory)) {
            assertEquals(2, files.count());
        }
        inspect(target, reader -> {
            assertEquals(count, reader.getNumImages(true));
            for (int index = 0; index < count; index++) {
                assertEquals(20 + index, reader.read(index).getRGB(2, 2) >> 16 & 255);
            }
        });
    }

    @Test
    void preservesLandscapeRotationAndUserUnits() throws Exception {
        Path target = directory.resolve("sizes.tif");
        convert(fixture(4), target, defaults(), null);
        inspect(target, reader -> {
            int[][] sizes = {{150, 224}, {300, 150}, {224, 150}, {300, 449}};
            for (int i = 0; i < sizes.length; i++) {
                assertEquals(sizes[i][0], reader.getWidth(i), "frame " + i);
                assertEquals(sizes[i][1], reader.getHeight(i), "frame " + i);
            }
        });
    }

    @ParameterizedTest
    @CsvSource({"RGB,NONE,1,3,8,150", "RGB,LZW,5,3,8,200",
            "GRAYSCALE,DEFLATE,32946,1,8,300", "BINARY,GROUP4,4,1,1,600",
            "BINARY,LZW,5,1,1,150", "GRAYSCALE,LZW,5,1,8,300"})
    void verifiesDpiCompressionAndColor(ConversionOptions.Color color, ConversionOptions.Compression compression,
                                        int compressionTag, int bands, int bits, int dpi) throws Exception {
        Path target = directory.resolve("options.tif");
        convert(fixture(1), target, new ConversionOptions(dpi, color, compression, null, false, true), null);
        inspect(target, reader -> {
            TIFFDirectory metadata = TIFFDirectory.createFromMetadata(reader.getImageMetadata(0));
            assertEquals(dpi, metadata.getTIFFField(282).getAsDouble(0));
            assertEquals(dpi, metadata.getTIFFField(283).getAsDouble(0));
            assertEquals(2, metadata.getTIFFField(296).getAsInt(0));
            assertEquals(compressionTag, metadata.getTIFFField(259).getAsInt(0));
            assertEquals(bands, reader.read(0).getRaster().getNumBands());
            assertEquals(bits, metadata.containsTIFFField(258) ? metadata.getTIFFField(258).getAsInt(0) : 1);
        });
    }

    @Test
    void customRangesDeduplicateAndSort() throws Exception {
        Path target = directory.resolve("range.tif");
        convert(fixture(10), target, new ConversionOptions(150, RGB, LZW, "8-10,5,1-3,2", false, true), null);
        inspect(target, reader -> {
            int[] markers = {20, 21, 22, 24, 27, 28, 29};
            assertEquals(markers.length, reader.getNumImages(true));
            for (int i = 0; i < markers.length; i++) {
                assertEquals(markers[i], reader.read(i).getRGB(2, 2) >> 16 & 255);
            }
        });
        assertArrayEquals(new int[] {4}, PageSelection.parse("5", 10));
        assertArrayEquals(new int[] {1, 2, 3}, PageSelection.parse("2-4", 10));
    }

    @ParameterizedTest
    @ValueSource(strings = {"", "0", "4-2", "2,", "a", "1-2-3", "11", "9999999999"})
    void rejectsInvalidRanges(String selection) {
        assertThrows(ConversionException.class, () -> PageSelection.parse(selection, 10));
    }

    @Test
    void handlesPasswordsAndPermissions() throws Exception {
        Path locked = PdfFixture.write(directory.resolve("locked.pdf"), 1, true, "fixture-password", true);
        Path target = directory.resolve("output.tif");
        assertTrue(assertThrows(ConversionException.class, () -> convert(locked, target, defaults(), ""))
                .getMessage().contains("password-protected"));
        assertTrue(assertThrows(ConversionException.class, () -> convert(locked, target, defaults(), "wrong"))
                .getMessage().contains("Incorrect PDF password"));
        assertEquals(1, convert(locked, target, defaults(), "fixture-password").pages);
        Path restricted = PdfFixture.write(directory.resolve("restricted.pdf"), 1, true, "fixture-password", false);
        assertTrue(assertThrows(ConversionException.class, () -> convert(restricted, directory.resolve("denied.tif"),
                defaults(), "fixture-password")).getMessage().contains("permissions"));
    }

    @Test
    void validatesPathsAndInvalidPdf() throws Exception {
        Path target = directory.resolve("output.tif");
        Path missing = directory.resolve("missing.pdf");
        assertTrue(assertThrows(ConversionException.class, () -> convert(missing, target, defaults(), null))
                .getMessage().contains("not found"));
        Files.writeString(missing, "invalid");
        assertTrue(assertThrows(ConversionException.class, () -> convert(missing, target, defaults(), null))
                .getMessage().contains("not a valid"));
        Path valid = fixture(1);
        assertThrows(ConversionException.class, () -> convert(valid, Path.of("relative.tif"), defaults(), null));
        assertThrows(ConversionException.class, () -> convert(valid, directory.resolve("bad.png"), defaults(), null));
        assertThrows(ConversionException.class, () -> converter.convert("bad\u0000path", target.toString(), defaults(), null));
        ConversionOptions noCreate = new ConversionOptions(150, RGB, LZW, null, false, false);
        assertThrows(ConversionException.class, () -> convert(valid, directory.resolve("missing/output.tiff"), noCreate, null));
        assertFalse(Files.exists(target));
    }

    @Test
    void handlesOverwriteAndPreservesExistingDestinationOnFailure() throws Exception {
        Path target = directory.resolve("output.tif");
        Path pdf = fixture(1);
        convert(pdf, target, defaults(), null);
        byte[] previous = Files.readAllBytes(target);
        assertThrows(ConversionException.class, () -> convert(pdf, target, defaults(), null));
        ConversionOptions overwrite = new ConversionOptions(150, RGB, LZW, null, true, true);
        Path huge = directory.resolve("huge.pdf");
        try (PDDocument document = new PDDocument()) {
            document.addPage(new PDPage(new PDRectangle(72, 72)));
            document.addPage(new PDPage(new PDRectangle(14_400, 14_400)));
            document.save(huge.toFile());
        }
        assertThrows(ConversionException.class, () -> convert(huge, target, overwrite, null));
        assertArrayEquals(previous, Files.readAllBytes(target));
        try (Stream<Path> files = Files.list(directory)) {
            assertEquals(3, files.count());
        }
        assertEquals(2, convert(fixture(2), target, overwrite, null).pages);
    }

    @Test
    void acceptsUnicodePathsWithSpaces() throws Exception {
        Path source = PdfFixture.write(directory.resolve("入 力.pdf"), 1, true, null, true);
        Path target = directory.resolve("Résumé/結果 file.tif");
        assertEquals(target, convert(source, target, defaults(), null).path);
        assertTrue(Files.exists(target));
    }

    @Test
    void concurrentConversionsAndNoOverwriteRace() throws Exception {
        Path pdf = fixture(3);
        Path shared = directory.resolve("shared.tif");
        var pool = Executors.newFixedThreadPool(4);
        try {
            Callable<Boolean> contender = () -> {
                try {
                    convert(pdf, shared, defaults(), null);
                    return true;
                } catch (ConversionException failure) {
                    assertTrue(failure.getMessage().contains("already exists"));
                    return false;
                }
            };
            var results = pool.invokeAll(List.of(contender, contender,
                    () -> convert(pdf, directory.resolve("separate-a.tif"), defaults(), null).pages == 3,
                    () -> convert(pdf, directory.resolve("separate-b.tif"), defaults(), null).pages == 3));
            assertNotEquals(results.get(0).get(), results.get(1).get());
            assertTrue(results.get(2).get());
            assertTrue(results.get(3).get());
            inspect(shared, reader -> assertEquals(3, reader.getNumImages(true)));
            try (Stream<Path> files = Files.list(directory)) {
                assertEquals(4, files.count());
            }
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void rejectsIncompatibleOrUnsupportedSettings() {
        assertThrows(ConversionException.class, () -> new ConversionOptions(96, RGB, LZW, null, false, false));
        assertThrows(ConversionException.class, () -> new ConversionOptions(150, RGB, GROUP4, null, false, false));
        assertThrows(ConversionException.class, () -> new ConversionOptions(150, RGB, null, null, false, false));
    }

    @Test
    void detectsFrameCountMismatch() throws Exception {
        Path target = directory.resolve("test.tif");
        convert(fixture(1), target, defaults(), null);
        assertTrue(assertThrows(ConversionException.class, () -> TiffSequence.validate(target, 2))
                .getMessage().contains("Expected 2 pages but found 1"));
    }

    private static void inspect(Path path, ReaderCheck check) throws IOException {
        try (var stream = new FileImageInputStream(path.toFile())) {
            ImageReader reader = ImageIO.getImageReadersByFormatName("TIFF").next();
            try {
                reader.setInput(stream);
                check.run(reader);
            } finally {
                reader.dispose();
            }
        }
    }

    interface ReaderCheck {
        void run(ImageReader reader) throws IOException;
    }
}
