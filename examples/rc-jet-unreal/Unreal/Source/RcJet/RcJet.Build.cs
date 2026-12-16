using UnrealBuildTool;
using System.IO;

public class RcJet : ModuleRules
{
    public RcJet(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        // Cesium native headers used by the game contain try/catch blocks.
        bEnableExceptions = true;
        PublicDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "InputCore", "ProceduralMeshComponent", "CesiumRuntime"
        });
        string runtime = Path.GetFullPath(Path.Combine(ModuleDirectory, "../../Flight"));
        PublicIncludePaths.Add(Path.Combine(runtime, "include"));
        PublicAdditionalLibraries.Add(Path.Combine(runtime, "lib/librc_jet_flight.so"));
        // Keep binaries and the editable SITL profile outside the pak, beside the game.
        foreach (string path in new[] {"lib/librc_jet_hook.so",
                                        "bin/arduplane", "bin/rc-jet-controller", "bdx.parm", "bdx.mesh"})
            RuntimeDependencies.Add("$(BinaryOutputDir)/Flight/" + path, Path.Combine(runtime, path));
        RuntimeDependencies.Add("$(BinaryOutputDir)/librc_jet_flight.so", Path.Combine(runtime, "lib/librc_jet_flight.so"));
    }
}
