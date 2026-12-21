using UnrealBuildTool;

public class RcJetTarget : TargetRules
{
    public RcJetTarget(TargetInfo target) : base(target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("RcJet");
    }
}
