package com.automationanywhere.documentconversion.core;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Iterator;
import javax.imageio.IIOImage;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.ImageTypeSpecifier;
import javax.imageio.ImageWriteParam;
import javax.imageio.ImageWriter;
import javax.imageio.plugins.tiff.BaselineTIFFTagSet;
import javax.imageio.plugins.tiff.TIFFDirectory;
import javax.imageio.plugins.tiff.TIFFField;
import javax.imageio.plugins.tiff.TIFFTag;
import javax.imageio.stream.FileImageInputStream;
import javax.imageio.stream.FileImageOutputStream;

final class TiffSequence implements AutoCloseable {
    private final ImageWriter writer;
    private final FileImageOutputStream output;
    private final ImageWriteParam settings;
    private final int dpi;

    TiffSequence(Path path, ConversionOptions options) throws IOException {
        dpi = options.dpi;
        writer = systemWriter();
        FileImageOutputStream stream = null;
        try {
            settings = writer.getDefaultWriteParam();
            String compression = options.compression.tiffName;
            settings.setCompressionMode(compression == null ? ImageWriteParam.MODE_DISABLED : ImageWriteParam.MODE_EXPLICIT);
            if (compression != null) {
                if (!Arrays.asList(settings.getCompressionTypes()).contains(compression)) {
                    throw new ConversionException("TIFF writer does not support compression " + compression + ".");
                }
                settings.setCompressionType(compression);
            }
            stream = new FileImageOutputStream(path.toFile());
            writer.setOutput(stream);
            writer.prepareWriteSequence(null);
            output = stream;
        } catch (IOException | RuntimeException failure) {
            writer.dispose();
            if (stream != null) {
                try {
                    stream.close();
                } catch (IOException closeFailure) {
                    failure.addSuppressed(closeFailure);
                }
            }
            throw failure;
        }
    }

    private static ImageWriter systemWriter() {
        Iterator<ImageWriter> providers = ImageIO.getImageWritersByFormatName("TIFF");
        while (providers.hasNext()) {
            ImageWriter candidate = providers.next();
            if (candidate.getClass().getModule() == ImageIO.class.getModule() && candidate.canWriteSequence()) {
                return candidate;
            }
            candidate.dispose();
        }
        throw new ConversionException("The Java TIFF sequence writer is unavailable. Check the Bot Runner Java runtime.");
    }

    long length() throws IOException {
        long length = output.length();
        if (length < 0) {
            throw new IOException("Cannot determine temporary TIFF size.");
        }
        return length;
    }

    void append(BufferedImage image) throws IOException {
        TIFFDirectory directory = TIFFDirectory.createFromMetadata(writer.getDefaultImageMetadata(
                ImageTypeSpecifier.createFromRenderedImage(image), settings));
        BaselineTIFFTagSet tags = BaselineTIFFTagSet.getInstance();
        for (int number : new int[] {BaselineTIFFTagSet.TAG_X_RESOLUTION, BaselineTIFFTagSet.TAG_Y_RESOLUTION}) {
            directory.addTIFFField(new TIFFField(tags.getTag(number), TIFFTag.TIFF_RATIONAL, 1,
                    new long[][] {{dpi, 1}}));
        }
        directory.addTIFFField(new TIFFField(tags.getTag(BaselineTIFFTagSet.TAG_RESOLUTION_UNIT),
                BaselineTIFFTagSet.RESOLUTION_UNIT_INCH));
        writer.writeToSequence(new IIOImage(image, null, directory.getAsMetadata()), settings);
    }

    void finish() throws IOException {
        writer.endWriteSequence();
    }

    @Override
    public void close() throws IOException {
        try {
            writer.dispose();
        } finally {
            output.close();
        }
    }

    static void validate(Path path, int expected) {
        try (FileImageInputStream input = new FileImageInputStream(path.toFile())) {
            Iterator<ImageReader> readers = ImageIO.getImageReadersByFormatName("TIFF");
            ImageReader reader = null;
            while (readers.hasNext() && reader == null) {
                ImageReader candidate = readers.next();
                if (candidate.getClass().getModule() == ImageIO.class.getModule()) {
                    reader = candidate;
                } else {
                    candidate.dispose();
                }
            }
            if (reader == null) {
                throw new ConversionException("Output validation failed: Java TIFF reader is unavailable.");
            }
            try {
                reader.setInput(input);
                int actual = reader.getNumImages(true);
                if (actual != expected) {
                    throw new ConversionException("Output validation failed: Expected " + expected + " pages but found " + actual + ".");
                }
                for (int index = 0; index < actual; index++) {
                    BufferedImage image = reader.read(index);
                    image.flush();
                }
            } finally {
                reader.dispose();
            }
        } catch (IOException failure) {
            throw new ConversionException("Output validation failed: Could not decode the generated TIFF.", failure);
        }
    }
}
