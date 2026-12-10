# PDF to Multi-page TIFF User Guide

Use this guide to install Document Conversion 1.0.0 and run its **Convert PDF to Multi-page TIFF** action in an Automation 360 Task Bot on Windows.

## Download and upload the package

1. Open this repository folder and go to [jar/](jar/). Download [document-conversion-1.0.0.jar](jar/document-conversion-1.0.0.jar) using the repository's **Download** or **Download raw file** option.
2. Sign in to your  Automation 360 Control Room with permission to upload packages. Use a registered Windows Bot Agent to run the test.
3. Go to **Manage > Packages > Add package**, select **Browse**, choose the downloaded JAR, and click **Upload package**.
4. On the confirmation screen, choose **Accept and enable**. Select version **1.0.0** in your test bot if prompted. [Automation Anywhere package upload instructions](https://docs.automationanywhere.com/r/cloud-manage/cloud-package-management/cloud-add-package-control-room)

## Configure and run a Task Bot

1. Open or create a **Task Bot**. In **Actions**, find **Document Conversion > Convert PDF to Multi-page TIFF** and add it to the bot.
2. In **Source PDF file**, select a PDF the Bot Runner can read, for example `C:\Invoices\Invoice.pdf`.
3. In **Destination TIFF file**, enter a full path including the new filename, for example `C:\Invoices\Converted\Invoice.tiff`. Use a location the Bot Runner can write to. The action creates the TIFF and, by default, any missing destination folders. Leave **Overwrite existing file** off to protect a TIFF with the same name.
4. For the first run, leave **Page selection** on **All pages**, **Resolution (DPI)** at **300**, **Color mode** on **Grayscale**, and **Compression** on **LZW**.
5. Assign **Generated TIFF path** to a String variable, such as `tiffPath`. The destination is where you want to save the file. The generated path is returned after successful conversion and can be passed to a later bot step.
6. Save and run the bot. For a two-page PDF, check that it creates one TIFF and that both pages are readable in order. Use a TIFF viewer or receiving application with multi-page navigation.

## Common issues

| What you see | What to check |
| --- | --- |
| Only the first page appears | Confirm **All pages** is selected and check the TIFF's frame count in a multi-page viewer. |
| The output file already exists | Use a new filename or enable **Overwrite existing file** if replacement is intended. |
| The bot cannot open the PDF or save the TIFF | Verify the paths and permissions from the Bot Runner account. For the first QA run, use a local NTFS folder. If production uses a network share, validate file creation and overwrite behavior on that share. |
| The PDF requires a password | Select the appropriate Credential Vault password attribute. The PDF must permit faithful printing. |
| Fine text is hard to read | Try 300 DPI with Grayscale. Use 600 DPI on a few pages if the source contains finer detail and the runner has enough memory. |

The package has passed local conversion tests. Verify upload and Task Bot execution on your Control Room and Bot Agent versions before production use. For the settings and their defaults, see the [Package Guide](Package-Guide.md).
