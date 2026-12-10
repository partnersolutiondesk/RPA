package com.automationanywhere.documentconversion.core;

import org.apache.pdfbox.rendering.ImageType;

public final class ConversionOptions {
    public enum Color {
        RGB(ImageType.RGB), GRAYSCALE(ImageType.GRAY), BINARY(ImageType.BINARY);

        final ImageType imageType;

        Color(ImageType imageType) {
            this.imageType = imageType;
        }
    }

    public enum Compression {
        NONE(null), LZW("LZW"), DEFLATE("Deflate"), GROUP4("CCITT T.6");

        final String tiffName;

        Compression(String tiffName) {
            this.tiffName = tiffName;
        }
    }

    public final int dpi;
    public final Color color;
    public final Compression compression;
    public final String pages;
    public final boolean overwrite;
    public final boolean createDirectory;

    public ConversionOptions(int dpi, Color color, Compression compression,
                             String pages, boolean overwrite, boolean createDirectory) {
        if (dpi != 150 && dpi != 200 && dpi != 300 && dpi != 600) {
            throw new ConversionException("Unsupported DPI. Choose 150, 200, 300 or 600.");
        }
        if (color == null || compression == null) {
            throw new ConversionException("Select a supported color mode and compression.");
        }
        if (compression == Compression.GROUP4 && color != Color.BINARY) {
            throw new ConversionException("CCITT Group 4 compression requires Black and White color mode.");
        }
        this.dpi = dpi;
        this.color = color;
        this.compression = compression;
        this.pages = pages;
        this.overwrite = overwrite;
        this.createDirectory = createDirectory;
    }
}
