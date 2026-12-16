package com.automationanywhere.aws.sigv4;

import static com.automationanywhere.commandsdk.model.AttributeType.CREDENTIAL;
import static com.automationanywhere.commandsdk.model.AttributeType.TEXT;
import static com.automationanywhere.commandsdk.model.DataType.STRING;

import com.automationanywhere.botcommand.data.Value;
import com.automationanywhere.botcommand.data.impl.StringValue;
import com.automationanywhere.botcommand.exception.BotCommandException;
import com.automationanywhere.commandsdk.annotations.BotCommand;
import com.automationanywhere.commandsdk.annotations.CommandPkg;
import com.automationanywhere.commandsdk.annotations.Execute;
import com.automationanywhere.commandsdk.annotations.Idx;
import com.automationanywhere.commandsdk.annotations.Pkg;
import com.automationanywhere.commandsdk.annotations.rules.CredentialAllowPassword;
import com.automationanywhere.commandsdk.annotations.rules.NotEmpty;
import com.automationanywhere.core.security.SecureString;

@BotCommand
@CommandPkg(
        label = "[[GenerateBedrockSignature.label]]",
        description = "[[GenerateBedrockSignature.description]]",
        node_label = "[[GenerateBedrockSignature.node_label]]",
        icon = "pkg.svg",
        name = "generateBedrockSignature",
        return_label = "[[GenerateBedrockSignature.return_label]]",
        return_type = STRING,
        return_required = true,
        multiple_returns = {})
public class GenerateBedrockSignature {

    @Execute
    public Value<String> action(
            @Idx(index = "1", type = CREDENTIAL)
            @Pkg(label = "[[GenerateBedrockSignature.accessKey.label]]")
            @NotEmpty @CredentialAllowPassword
            SecureString accessKey,

            @Idx(index = "2", type = CREDENTIAL)
            @Pkg(label = "[[GenerateBedrockSignature.secretKey.label]]")
            @NotEmpty @CredentialAllowPassword
            SecureString secretKey,

            @Idx(index = "3", type = CREDENTIAL)
            @Pkg(label = "[[GenerateBedrockSignature.sessionToken.label]]")
            @CredentialAllowPassword
            SecureString sessionToken,

            @Idx(index = "4", type = TEXT)
            @Pkg(label = "[[GenerateBedrockSignature.url.label]]")
            @NotEmpty
            String url,

            @Idx(index = "5", type = TEXT)
            @Pkg(label = "[[GenerateBedrockSignature.region.label]]")
            @NotEmpty
            String region,

            @Idx(index = "6", type = TEXT)
            @Pkg(label = "[[GenerateBedrockSignature.payload.label]]")
            @NotEmpty
            String payload) {
        try {
            String token = sessionToken == null ? "" : sessionToken.getInsecureString();
            return new StringValue(BedrockSigV4Signer.signToJson(
                    accessKey.getInsecureString(), secretKey.getInsecureString(), token,
                    url, region, payload));
        } catch (IllegalArgumentException e) {
            throw new BotCommandException("Invalid input: " + e.getMessage(), e);
        }
    }
}
