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
        string libExt = Target.Platform == UnrealTargetPlatform.Mac ? "dylib" : "so";
        string flightLib = "librc_jet_flight." + libExt;
        string hookLib = "lib/librc_jet_hook." + libExt;
        PublicIncludePaths.Add(Path.Combine(runtime, "include"));
        PublicAdditionalLibraries.Add(Path.Combine(runtime, "lib/" + flightLib));
        // Keep binaries and the editable SITL profile outside the pak, beside the game.
        // On Mac, UBT automatically adds @executable_path/ and staged RPATHs and copies
        // $(BinaryOutputDir)/*.dylib into RcJet.app/Contents/MacOS/.
        foreach (string path in new[] { hookLib, "bin/arduplane", "bin/rc-jet-controller", "bdx.parm", "bdx.mesh" })
            RuntimeDependencies.Add("$(BinaryOutputDir)/Flight/" + path, Path.Combine(runtime, path));
        RuntimeDependencies.Add("$(BinaryOutputDir)/" + flightLib, Path.Combine(runtime, "lib/" + flightLib));
    }
}
