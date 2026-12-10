package com.automationanywhere.documentconversion.core;

import java.lang.management.ManagementFactory;
import java.lang.management.MemoryType;
import java.nio.file.Files;
import java.nio.file.Path;

public final class Benchmark {
    private Benchmark() {}

    public static void main(String[] args) throws Exception {
        Path directory = Files.createDirectories(Path.of(args[0]).toAbsolutePath());
        ConversionOptions options = new ConversionOptions(300, ConversionOptions.Color.GRAYSCALE,
                ConversionOptions.Compression.LZW, null, true, true);
        System.out.println("pages,elapsed_ms,output_bytes,max_heap_pool_peak_bytes");
        for (int pages : new int[] {1, 10, 50, 100}) {
            boolean sample = pages == 10;
            Path pdf = PdfFixture.write(directory.resolve(sample ? "sample-input.pdf" : pages + ".pdf"),
                    pages, false, null, true);
            Path tiff = directory.resolve(sample ? "sample-output.tiff" : pages + ".tiff");
            var pools = ManagementFactory.getMemoryPoolMXBeans();
            pools.forEach(pool -> pool.resetPeakUsage());
            var result = new PdfToTiff().convert(pdf.toString(), tiff.toString(), options, "");
            long peak = pools.stream().filter(pool -> pool.getType() == MemoryType.HEAP)
                    .mapToLong(pool -> pool.getPeakUsage().getUsed()).max().orElse(0);
            System.out.printf("%d,%d,%d,%d%n", pages, result.duration.toMillis(), result.bytes, peak);
        }
    }
}
