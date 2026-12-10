package com.automationanywhere.documentconversion;

import com.automationanywhere.botcommand.data.Value;
import com.automationanywhere.botcommand.data.impl.StringValue;
import com.automationanywhere.botcommand.exception.BotCommandException;
import com.automationanywhere.commandsdk.annotations.BotCommand;
import com.automationanywhere.commandsdk.annotations.CommandPkg;
import com.automationanywhere.commandsdk.annotations.Execute;
import com.automationanywhere.commandsdk.annotations.Idx;
import com.automationanywhere.commandsdk.annotations.Pkg;
import com.automationanywhere.commandsdk.annotations.rules.CredentialAllowPassword;
import com.automationanywhere.commandsdk.annotations.rules.LocalFile;
import com.automationanywhere.commandsdk.annotations.rules.NotEmpty;
import com.automationanywhere.core.security.SecureString;
import com.automationanywhere.documentconversion.core.ConversionException;
import com.automationanywhere.documentconversion.core.ConversionOptions;
import com.automationanywhere.documentconversion.core.PdfToTiff;

import static com.automationanywhere.commandsdk.model.AttributeType.CHECKBOX;
import static com.automationanywhere.commandsdk.model.AttributeType.CREDENTIAL;
import static com.automationanywhere.commandsdk.model.AttributeType.FILE;
import static com.automationanywhere.commandsdk.model.AttributeType.SELECT;
import static com.automationanywhere.commandsdk.model.AttributeType.TEXT;
import static com.automationanywhere.commandsdk.model.DataType.BOOLEAN;
import static com.automationanywhere.commandsdk.model.DataType.STRING;

@BotCommand
@CommandPkg(name = "convertPdfToMultiPageTiff", label = "[[action.label]]",
        description = "[[action.description]]", icon = "pkg.svg",
        return_type = STRING, return_required = true, return_label = "[[action.output]]")
public class ConvertPdfToTiff {
    @Execute
    public Value<String> convert(
            @Idx(index = "1", type = FILE) @Pkg(label = "[[source]]") @NotEmpty @LocalFile String source,
            @Idx(index = "2", type = TEXT) @Pkg(label = "[[target]]") @NotEmpty String destination,

            @Idx(index = "3", type = SELECT, options = {
                @Idx.Option(index = "3.1", pkg = @Pkg(label = "150", value = "150")),
                @Idx.Option(index = "3.2", pkg = @Pkg(label = "200", value = "200")),
                @Idx.Option(index = "3.3", pkg = @Pkg(label = "300", value = "300")),
                @Idx.Option(index = "3.4", pkg = @Pkg(label = "600", value = "600"))
            })
            @Pkg(label = "[[dpi]]", default_value = "300", default_value_type = STRING) String dpi,

            @Idx(index = "4", type = SELECT, options = {
                @Idx.Option(index = "4.1", pkg = @Pkg(label = "[[RGB]]", value = "RGB")),
                @Idx.Option(index = "4.2", pkg = @Pkg(label = "[[GRAYSCALE]]", value = "GRAYSCALE")),
                @Idx.Option(index = "4.3", pkg = @Pkg(label = "[[BINARY]]", value = "BINARY"))
            })
            @Pkg(label = "[[color]]", default_value = "GRAYSCALE", default_value_type = STRING) String color,

            @Idx(index = "5", type = SELECT, options = {
                @Idx.Option(index = "5.1", pkg = @Pkg(label = "[[NONE]]", value = "NONE")),
                @Idx.Option(index = "5.2", pkg = @Pkg(label = "[[LZW]]", value = "LZW")),
                @Idx.Option(index = "5.3", pkg = @Pkg(label = "[[DEFLATE]]", value = "DEFLATE")),
                @Idx.Option(index = "5.4", pkg = @Pkg(label = "[[GROUP4]]", value = "GROUP4"))
            })
            @Pkg(label = "[[compression]]", default_value = "LZW", default_value_type = STRING) String compression,

            @Idx(index = "6", type = SELECT, options = {
                @Idx.Option(index = "6.1", pkg = @Pkg(label = "[[ALL]]", value = "ALL")),
                @Idx.Option(index = "6.2", pkg = @Pkg(label = "[[CUSTOM]]", value = "CUSTOM"))
            })
            @Pkg(label = "[[selection]]", default_value = "ALL", default_value_type = STRING) String selection,

            @Idx(index = "7", type = TEXT) @Pkg(label = "[[range]]", description = "[[rangeHelp]]") String range,
            @Idx(index = "8", type = CREDENTIAL) @Pkg(label = "[[password]]")
            @CredentialAllowPassword SecureString password,
            @Idx(index = "9", type = CHECKBOX)
            @Pkg(label = "[[overwrite]]", default_value = "false", default_value_type = BOOLEAN) Boolean overwrite,
            @Idx(index = "10", type = CHECKBOX)
            @Pkg(label = "[[mkdir]]", default_value = "true", default_value_type = BOOLEAN) Boolean createDirectory) {
        try {
            String selectionMode = defaultValue(selection, "ALL");
            if (!selectionMode.equals("ALL") && !selectionMode.equals("CUSTOM")) {
                throw new ConversionException("Select All pages or Custom page range.");
            }
            String selectedPages = selectionMode.equals("ALL") ? null : defaultValue(range, "");
            ConversionOptions options = new ConversionOptions(Integer.parseInt(defaultValue(dpi, "300")),
                    ConversionOptions.Color.valueOf(defaultValue(color, "GRAYSCALE")),
                    ConversionOptions.Compression.valueOf(defaultValue(compression, "LZW")), selectedPages,
                    Boolean.TRUE.equals(overwrite), !Boolean.FALSE.equals(createDirectory));
            PdfToTiff.Result result = new PdfToTiff().convert(source, destination, options,
                    password == null ? "" : password.getInsecureString());
            return new StringValue(result.path.toString());
        } catch (ConversionException failure) {
            throw new BotCommandException(failure.getMessage());
        } catch (IllegalArgumentException failure) {
            throw new BotCommandException("Invalid action settings. Check resolution, color mode and compression.");
        }
    }

    private static String defaultValue(String value, String fallback) {
        return value == null ? fallback : value;
    }
}
