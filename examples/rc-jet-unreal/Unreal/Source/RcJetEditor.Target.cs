using UnrealBuildTool;

public class RcJetEditorTarget : TargetRules
{
    public RcJetEditorTarget(TargetInfo target) : base(target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("RcJet");
    }
}
