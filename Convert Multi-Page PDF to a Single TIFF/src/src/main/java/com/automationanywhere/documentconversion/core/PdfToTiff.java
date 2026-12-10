package com.automationanywhere.documentconversion.core;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.AccessDeniedException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.time.Duration;

import org.apache.pdfbox.Loader;
import org.apache.pdfbox.io.IOUtils;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.encryption.InvalidPasswordException;
import org.apache.pdfbox.rendering.PDFRenderer;

public final class PdfToTiff {
    private static final long MAX_TIFF_BYTES = 1_900_000_000L;
    private static final long MAX_PIXELS = 40_000_000L;

    public static final class Result {
        public final Path path;
        public final int pages;
        public final long bytes;
        public final Duration duration;

        Result(Path path, int pages, long bytes, Duration duration) {
            this.path = path;
            this.pages = pages;
            this.bytes = bytes;
            this.duration = duration;
        }
    }

    public Result convert(String sourcePath, String destinationPath, ConversionOptions options, String password) {
        long start = System.nanoTime();
        Path source = absolutePath(sourcePath, "Source PDF");
        Path target = absolutePath(destinationPath, "Destination TIFF");
        Path directory = target.getParent();
        if (directory == null || !target.getFileName().toString().matches("(?i).+\\.tiff?")) {
            throw new ConversionException("Destination must name a .tif or .tiff file.");
        }

        try {
            validateSource(source);
            validateDestination(source, target, directory, options);
            String secret = password == null ? "" : password;
            try (TemporaryOutput output = new TemporaryOutput(directory)) {
                int pages;
                try (PDDocument document = open(source, secret)) {
                    if (!document.getCurrentAccessPermission().canPrint()
                            || !document.getCurrentAccessPermission().canPrintFaithful()) {
                        throw new ConversionException("PDF permissions do not allow faithful printing or rendering.");
                    }
                    int[] selection = PageSelection.parse(options.pages, document.getNumberOfPages());
                    pages = selection.length;
                    write(document, selection, output.path, options);
                }
                TiffSequence.validate(output.path, pages);
                long size = Files.size(output.path);
                publish(output.path, target, options.overwrite);
                return new Result(target, pages, size, Duration.ofNanos(System.nanoTime() - start));
            }
        } catch (FileAlreadyExistsException failure) {
            throw new ConversionException("Destination already exists or a parent path conflicts: " + target, failure);
        } catch (AccessDeniedException failure) {
            throw new ConversionException("Access denied. Check source and destination permissions and close any application locking the TIFF: " + target, failure);
        } catch (AtomicMoveNotSupportedException failure) {
            throw new ConversionException("The destination filesystem does not support atomic replacement: " + directory, failure);
        } catch (IOException failure) {
            throw new ConversionException("Conversion I/O failed. Check free disk space, path permissions and file locks: " + target, failure);
        } catch (ConversionException failure) {
            throw failure;
        } catch (RuntimeException failure) {
            throw new ConversionException("Unexpected PDF to TIFF conversion failure.", failure);
        }
    }

    private static Path absolutePath(String raw, String label) {
        try {
            if (raw != null && !raw.isBlank()) {
                Path path = Path.of(raw);
                if (path.isAbsolute()) {
                    return path.normalize();
                }
            }
        } catch (InvalidPathException failure) {
            throw new ConversionException(label + " path is invalid.", failure);
        }
        throw new ConversionException(label + " requires an absolute path.");
    }

    private static void validateSource(Path source) throws IOException {
        BasicFileAttributes attributes;
        try {
            attributes = Files.readAttributes(source, BasicFileAttributes.class);
        } catch (java.nio.file.NoSuchFileException missing) {
            throw new ConversionException("Source PDF file was not found: " + source, missing);
        }
        if (!attributes.isRegularFile() || !Files.isReadable(source)) {
            throw new ConversionException("Source PDF must be a readable regular file: " + source);
        }
        if (attributes.size() > MAX_TIFF_BYTES) {
            throw new ConversionException("Source PDF exceeds the 1.9 GB processing limit.");
        }
    }

    private static void validateDestination(Path source, Path target, Path directory,
                                            ConversionOptions options) throws IOException {
        if (options.createDirectory) {
            Files.createDirectories(directory);
        }
        if (!Files.isDirectory(directory)) {
            throw new ConversionException("Destination directory does not exist or is inaccessible: " + directory);
        }
        if (Files.exists(target, LinkOption.NOFOLLOW_LINKS)) {
            if (!Files.isRegularFile(target, LinkOption.NOFOLLOW_LINKS) || Files.isSameFile(source, target)) {
                throw new ConversionException("Destination must be a separate regular file and cannot be a symbolic link: " + target);
            }
            if (!options.overwrite) {
                throw new FileAlreadyExistsException(target.toString());
            }
        }
        if (!Files.isWritable(directory)) {
            throw new ConversionException("Destination directory is not writable: " + directory);
        }
    }

    private static PDDocument open(Path source, String password) {
        try {
            return Loader.loadPDF(source.toFile(), password, IOUtils.createTempFileOnlyStreamCache());
        } catch (InvalidPasswordException failure) {
            throw new ConversionException(password.isEmpty()
                    ? "Source PDF is password-protected. Supply its PDF password."
                    : "Incorrect PDF password.", failure);
        } catch (IOException failure) {
            throw new ConversionException("Source file is not a valid readable PDF or is corrupted: " + source, failure);
        }
    }

    private static void write(PDDocument document, int[] selection, Path output,
                              ConversionOptions options) throws IOException {
        PDFRenderer renderer = new PDFRenderer(document);
        renderer.setSubsamplingAllowed(true);
        try (TiffSequence sequence = new TiffSequence(output, options)) {
            for (int index : selection) {
                PDPage page = document.getPage(index);
                float scale = options.dpi / 72f * page.getUserUnit();
                long bytes = estimateBytes(page, scale, index);
                if (sequence.length() + bytes > MAX_TIFF_BYTES) {
                    throw new ConversionException("Document exceeds the 1.9 GB classic TIFF processing limit.");
                }
                long free = Files.getFileStore(output).getUsableSpace();
                if (free < bytes) {
                    throw new ConversionException("Insufficient disk space to safely encode PDF page " + (index + 1) + ".");
                }
                BufferedImage image = null;
                try {
                    image = renderer.renderImage(index, scale, options.color.imageType);
                    sequence.append(image);
                } catch (IOException | RuntimeException failure) {
                    throw new ConversionException("TIFF conversion failed while processing page " + (index + 1)
                            + ". Check the PDF and available disk space.", failure);
                } finally {
                    if (image != null) {
                        image.flush();
                    }
                }
            }
            sequence.finish();
        }
    }

    private static long estimateBytes(PDPage page, float scale, int index) {
        double width = Math.ceil(page.getCropBox().getWidth() * scale);
        double height = Math.ceil(page.getCropBox().getHeight() * scale);
        double pixels = width * height;
        long heapBudget = Runtime.getRuntime().maxMemory() / 3;
        if (!(width >= 1 && height >= 1 && width <= 32_768 && height <= 32_768
                && pixels <= MAX_PIXELS && pixels * 12 <= heapBudget)) {
            throw new ConversionException("PDF page " + (index + 1) + " exceeds safe raster dimensions or heap budget. Reduce DPI.");
        }
        return (long) pixels * 8 + 1_048_576;
    }

    private static void publish(Path temporary, Path target, boolean overwrite) throws IOException {
        if (overwrite) {
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } else {
            // A hard link publishes the completed file atomically and fails if another caller owns the name.
            try {
                Files.createLink(target, temporary);
            } catch (UnsupportedOperationException failure) {
                throw new ConversionException("The destination filesystem does not support atomic no-overwrite publication using hard links.", failure);
            }
        }
    }

    private static final class TemporaryOutput implements AutoCloseable {
        final Path path;

        TemporaryOutput(Path directory) throws IOException {
            path = Files.createTempFile(directory, ".document-conversion-", ".tmp");
        }

        @Override
        public void close() throws IOException {
            Files.deleteIfExists(path);
        }
    }
}
