# PDF to Multi-page TIFF Package Guide

**Document Conversion 1.0.0** includes one Automation 360 action, **Convert PDF to Multi-page TIFF**. It turns a PDF into one TIFF file and keeps the selected pages in their original order. For example, a ten-page PDF produces one TIFF with ten pages when **All pages** is selected.

The Windows Bot Runner uses Java and the PDFBox library bundled in the JAR to render the PDF. Java ImageIO writes the TIFF. The action checks the expected number of pages and reads each one back before publishing the file. Conversion runs on the Bot Runner and requires no external conversion service or public internet access. An on-premises runner still needs its normal internal Control Room connection and access to any file share the bot uses.

## Settings at a glance

| Setting | What it means | Default |
| --- | --- | --- |
| Source PDF file | The PDF to convert. The Bot Runner must be able to read it. | Required |
| Destination TIFF file | Where to save the result. Give the full filename ending in `.tif` or `.tiff`. The file can be new. | Required |
| Resolution (DPI) | How finely each page is drawn. Choose **150**, **200**, **300**, or **600**. Higher DPI needs more time and memory. | 300 |
| Color mode | **Grayscale** keeps shades of gray. **RGB color** keeps color. **Black and white (1-bit)** reduces each pixel to black or white. | Grayscale |
| Compression | **LZW** and **Deflate** compress the rendered image without losing detail. **Uncompressed** generally produces a larger file. **CCITT Group 4** is for **Black and white (1-bit)** only. | LZW |
| Page selection | Include **All pages** or choose **Custom page range** to include a subset. | All pages |
| Custom page range | Enter page numbers like `2` or ranges like `1-3,5,8-10`. Pages are numbered from 1. Duplicate selections are included once, in PDF order. | Empty |
| PDF password | Choose a password attribute from Credential Vault for a protected PDF. | Empty |
| Overwrite existing file | Allow the bot to replace a TIFF with the same filename after successful conversion. | Off |
| Create destination directory | Allow the bot to create missing destination folders. | On |
| Generated TIFF path | The full file path returned on success. Assign it to a String variable for later bot steps. | Required output variable |

Start with **300 DPI, Grayscale, LZW, and All pages** for a typical invoice. Use **RGB color** if a color stamp or note matters. Use **Black and white (1-bit)** with **CCITT Group 4** if the receiving system requires bilevel TIFF, and check that faint marks remain legible. Try 200 DPI for clear text in large batches or 600 DPI for fine detail. Confirm that the receiving application can open every page.

## Repository contents and source build

- [jar/](jar/) contains the compiled Automation 360 package.
- [src/](src/) contains the Gradle project, Java code, resources, and automated tests.
- The [User Guide](User-Guide.md) covers download, Control Room upload, and bot configuration.

To rebuild, use **JDK 11** and obtain the two SDK JARs from the official **Automation 360 Package SDK 2.13.0**. Place `package-compileonly-sdk-1.7.0.jar` and `package-runtime-sdk-1.0.0.jar` into a `libs` folder inside this repository's `src` folder. From that `src` folder, run `.\gradlew.bat clean build shadowJar`. Find the uploadable artifact at `build/libs/document-conversion-1.0.0.jar`. The Gradle Wrapper is pinned to 7.6.2. An uncached build needs access to Gradle and the dependency repositories. [Official Automation 360 Package SDK](https://docs.automationanywhere.com/r/automation-360/cloud-create-package-overview)
