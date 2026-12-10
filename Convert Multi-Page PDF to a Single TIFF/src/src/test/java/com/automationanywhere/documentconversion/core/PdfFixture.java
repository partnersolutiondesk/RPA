package com.automationanywhere.documentconversion.core;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.encryption.AccessPermission;
import org.apache.pdfbox.pdmodel.encryption.StandardProtectionPolicy;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.apache.pdfbox.pdmodel.graphics.image.LosslessFactory;

final class PdfFixture {
    private PdfFixture() {}

    static Path write(Path path, int count, boolean mixed, String password, boolean allowPrinting) throws IOException {
        try (PDDocument document = new PDDocument()) {
            PDType1Font font = new PDType1Font(Standard14Fonts.FontName.HELVETICA);
            for (int index = 0; index < count; index++) {
                PDRectangle bounds = !mixed ? PDRectangle.LETTER
                        : index == 1 ? new PDRectangle(144, 72) : new PDRectangle(72, 108);
                PDPage page = new PDPage(bounds);
                if (mixed && index == 2) {
                    page.setRotation(90);
                }
                if (mixed && index == 3) {
                    page.setUserUnit(2);
                }
                document.addPage(page);
                try (PDPageContentStream content = new PDPageContentStream(document, page)) {
                    Color marker = new Color(20 + index, 45, 190);
                    content.setNonStrokingColor(marker);
                    content.addRect(0, 0, bounds.getWidth(), bounds.getHeight());
                    content.fill();
                    if (index % 2 == 0) {
                        content.beginText();
                        content.setFont(font, 10);
                        content.setNonStrokingColor(Color.WHITE);
                        content.newLineAtOffset(8, 20);
                        content.showText("Synthetic page " + (index + 1));
                        content.endText();
                    } else {
                        BufferedImage scan = new BufferedImage(60, 40, BufferedImage.TYPE_INT_RGB);
                        scan.setRGB(30, 20, Color.WHITE.getRGB());
                        content.drawImage(LosslessFactory.createFromImage(document, scan), 8, 8, 48, 32);
                        scan.flush();
                    }
                }
            }
            if (password != null) {
                AccessPermission access = new AccessPermission();
                access.setCanPrint(allowPrinting);
                access.setCanPrintFaithful(allowPrinting);
                StandardProtectionPolicy policy = new StandardProtectionPolicy("fixture-owner", password, access);
                policy.setEncryptionKeyLength(128);
                document.protect(policy);
            }
            document.save(path.toFile());
        }
        return path;
    }
}
