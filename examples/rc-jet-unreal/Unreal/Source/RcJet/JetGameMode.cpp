#include "JetGameMode.h"
#include "JetWorker.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Cesium3DTileset.h"
#include "CesiumGeoreference.h"
#include "CesiumIonRasterOverlay.h"
#include "CesiumSampleHeightResult.h"
#include "CesiumSunSky.h"
#include "CesiumUrlTemplateRasterOverlay.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/AudioComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/VolumetricCloudComponent.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "GameFramework/WorldSettings.h"
#include "InputCoreTypes.h"
#include "Materials/MaterialInterface.h"
#include "Misc/FileHelper.h"
#include "ProceduralMeshComponent.h"
#include "Serialization/MemoryReader.h"
#include "Sound/SoundWaveProcedural.h"
#include "UnrealClient.h"

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RcJet, "RcJet");

namespace {
struct FReviewShot {
    const TCHAR* Name;
    double Seconds;
    int32 Camera = FJetCamera::Horizon;
};

// Seconds since control handover in the matching controller script.
TConstArrayView<FReviewShot> ReviewShots(bool Aerobatics)
{
    static constexpr FReviewShot Flyby[] = {
        { TEXT("level"), 3 }, { TEXT("bank"), 9 }, { TEXT("sun"), 13 },
        { TEXT("descent"), 19 }, { TEXT("gameplay"), 23 },
    };
    static constexpr FReviewShot Rolls[] = {
        { TEXT("fbwa"), 2.5 }, { TEXT("horizon"), 5.46 }, { TEXT("acro"), 5.78 },
        { TEXT("manual"), 14.55 }, { TEXT("aircraft"), 14.96, FJetCamera::Aircraft },
        { TEXT("fpv"), 22, FJetCamera::FPV },
    };
    if (Aerobatics)
        return Rolls;
    return Flyby;
}
} // namespace

AJetGameMode::AJetGameMode()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = true;
    DefaultPawnClass = nullptr;
    HUDClass = AJetHUD::StaticClass();
}

bool AJetGameMode::LoadJet()
{
    TArray<uint8> Bytes;
    if (!FFileHelper::LoadFileToArray(Bytes, *(Runtime / TEXT("bdx.mesh"))))
        return false;
    FMemoryReader Reader(Bytes);
    uint32 Magic = 0;
    Reader << Magic;
    if (Magic != 0x31584442)
        return false;
    auto* Body = GetWorld()->SpawnActor<AActor>();
    Jet = NewObject<UProceduralMeshComponent>(Body, TEXT("BDX"));
    Body->SetRootComponent(Jet);
    Jet->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Jet->RegisterComponent();
    auto* Paint = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/Flight/M_BDX.M_BDX"));
    if (!Paint)
        return false;
    for (int32 Part = 0; Part < 4; ++Part) {
        int32 Count = 0, NumIndices = 0;
        Reader << Count << NumIndices;
        if (Count <= 0 || Count > 100000 || NumIndices <= 0 || NumIndices % 3 || NumIndices > 600000
            || Reader.TotalSize() - Reader.Tell() < Count * 24 + NumIndices * 4)
            return false;
        TArray<FVector> Vertices, Normals;
        TArray<FVector2D> Plan, Detail;
        TArray<int32> Indices;
        for (int32 I = 0; I < Count; ++I) {
            float V[6];
            Reader.Serialize(V, sizeof(V));
            Vertices.Emplace(V[0], V[1], V[2]);
            Normals.Emplace(V[3], V[4], V[5]);
            Plan.Emplace(V[0] * 0.01, V[1] * 0.01);
            Detail.Emplace(V[2] * 0.01, Part);
        }
        Indices.SetNumUninitialized(NumIndices);
        Reader.Serialize(Indices.GetData(), NumIndices * sizeof(int32));
        for (int32 Index : Indices)
            if (Index < 0 || Index >= Count)
                return false;
        Jet->CreateMeshSection_LinearColor(
            Part, Vertices, Indices, Normals, Plan, Detail, {}, {}, {}, {}, false);
        Jet->SetMaterial(Part, Paint);
    }
    return !Reader.IsError() && Reader.AtEnd();
}

void AJetGameMode::BeginPlay()
{
    Super::BeginPlay();
    GetWorld()->GetWorldSettings()->bEnableWorldBoundsChecks = false;
    const FString RuntimeCandidates[] = {
        FPaths::ConvertRelativePathToFull(FPaths::Combine(FPlatformProcess::BaseDir(), TEXT("Flight"))),
        FPaths::ConvertRelativePathToFull(
            FPaths::ProjectDir() / TEXT("Binaries") / FPlatformProcess::GetBinariesSubdirectory() / TEXT("Flight")),
        FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / TEXT("Flight")),
    };
    Runtime = RuntimeCandidates[0];
    for (const FString& Candidate : RuntimeCandidates) {
        if (FPaths::FileExists(Candidate / TEXT("bdx.parm"))) {
            Runtime = Candidate;
            break;
        }
    }
    FParse::Value(FCommandLine::Get(), TEXT("JetCapture="), CapturePath);
    RestartPending = FParse::Param(FCommandLine::Get(), TEXT("JetRestartCheck"));
    Aerobatics = !CapturePath.IsEmpty() && FParse::Param(FCommandLine::Get(), TEXT("JetAerobatics"));
    if (!CapturePath.IsEmpty())
        IFileManager::Get().MakeDirectory(*CapturePath, true);
    Camera = GetWorld()->SpawnActor<ACameraActor>();
    auto* Lens = Camera->GetCameraComponent();
    Lens->SetFieldOfView(58.f);
    auto& PP = Lens->PostProcessSettings;
    PP.bOverride_AutoExposureMinBrightness = PP.bOverride_AutoExposureMaxBrightness = true;
    PP.AutoExposureMinBrightness = 11.5f;
    PP.AutoExposureMaxBrightness = 14.5f;
    PP.bOverride_BloomIntensity = true;
    PP.BloomIntensity = 0.23f;
    PP.bOverride_WhiteTemp = true;
    PP.WhiteTemp = 6950.f;
    PP.bOverride_ColorContrast = true;
    PP.ColorContrast = FVector4(1.035, 1.035, 1.035, 1);
    PP.bOverride_VignetteIntensity = true;
    PP.VignetteIntensity = 0.26f;
    PP.bOverride_MotionBlurAmount = true;
    PP.MotionBlurAmount = 0;
    if (!LoadJet()) {
        Message = TEXT("Aircraft assets missing. Rebuild the game.");
        return;
    }
    Jet->SetVisibility(false);
    RestartFlight();
}

void AJetGameMode::SetupField()
{
    Geo = ACesiumGeoreference::GetDefaultGeoreference(this);
    const FVector Field(Frame.site[1], Frame.site[0], Frame.site[2]);
    Geo->SetOriginLongitudeLatitudeHeight(Field);
    auto* Sun = GetWorld()->SpawnActor<ACesiumSunSky>();
    Sun->Year = 2026;
    Sun->Month = 10;
    Sun->Day = 10;
    Sun->TimeZone = -8;
    Sun->UseDaylightSavingTime = false;
    Sun->SolarTime = 16.55;
    Sun->UpdateSun();
    ToSun = -Sun->DirectionalLight->GetForwardVector();
    Sun->DirectionalLight->SetIntensity(51000.f);
    Sun->DirectionalLight->SetLightSourceAngle(0.72f);
    Sun->DirectionalLight->SetDynamicShadowDistanceMovableLight(35000.f);
    Sun->DirectionalLight->bCastCloudShadows = true;
    Sun->DirectionalLight->CloudShadowStrength = 0.45f;
    Sun->SkyLight->SetRealTimeCaptureEnabled(true);
    auto* Clouds = NewObject<UVolumetricCloudComponent>(Sun, TEXT("MojaveClouds"));
    Clouds->SetupAttachment(Sun->GetRootComponent());
    Clouds->SetLayerBottomAltitude(3.2f);
    Clouds->SetLayerHeight(4.0f);
    Clouds->SetViewSampleCountScale(0.55f);
    Clouds->SetShadowViewSampleCountScale(0.35f);
    Clouds->RegisterComponent();
    auto* Haze = NewObject<UExponentialHeightFogComponent>(Sun, TEXT("DesertHaze"));
    Haze->SetupAttachment(Sun->GetRootComponent());
    Haze->SetFogDensity(0.012f);
    Haze->SetFogHeightFalloff(0.16f);
    Haze->SetStartDistance(18000.f);
    Haze->SetFogMaxOpacity(0.55f);
    Haze->SetFogInscatteringColor(FLinearColor::Black);
    Haze->SetDirectionalInscatteringColor(FLinearColor::Black);
    Haze->RegisterComponent();
    HasField = true;
    LoadTerrain();
}

void AJetGameMode::LoadTerrain()
{
    const FVector Field(Frame.site[1], Frame.site[0], Frame.site[2]);
    TerrainError.Empty();
    if (Terrain) {
        Terrain->Destroy();
        Terrain = nullptr;
    }

    // Test-only local 3D Tiles fixture. Never silently substitute local data
    // for streamed World Terrain and imagery when an ion token is missing.
    FString Fixture;
    if (FParse::Value(FCommandLine::Get(), TEXT("JetFixture="), Fixture)) {
        Terrain = GetWorld()->SpawnActor<ACesium3DTileset>();
        Terrain->SetGeoreference(Geo);
        Terrain->SetCreatePhysicsMeshes(false);
        Terrain->SetTilesetSource(ETilesetSource::FromUrl);
        Terrain->SetUrl(TEXT("file://") + FPaths::ConvertRelativePathToFull(Fixture));
        if (FParse::Param(FCommandLine::Get(), TEXT("JetUSGS"))) {
            auto* Imagery = NewObject<UCesiumUrlTemplateRasterOverlay>(Terrain, TEXT("USGSImagery"));
            Imagery->TemplateUrl = TEXT("https://basemap.nationalmap.gov/arcgis/rest/services/"
                                        "USGSImageryOnly/MapServer/tile/{z}/{reverseY}/{x}");
            Imagery->MaximumLevel = 16;
            Imagery->MaterialLayerKey = TEXT("Overlay0");
            Imagery->SetMaximumSimultaneousTileLoads(4);
            Terrain->AddInstanceComponent(Imagery);
            Imagery->RegisterComponent();
            Imagery->Activate(true);
            USGS = true;
        }
        HasGround = true;
        UE_LOG(LogTemp, Display, TEXT("RCJET fixture local Mojave survey USGS=%d"), int32(USGS));
        return;
    }

    FString Token;
    const auto TokenPath
        = FPlatformMisc::GetEnvironmentVariable(TEXT("HOME")) / TEXT(".config/rc-jet/cesium-ion-token");
    if (!FFileHelper::LoadFileToString(Token, *TokenPath) || Token.TrimStartAndEnd().IsEmpty()) {
        TerrainError = TEXT("Configure ~/.config/rc-jet/cesium-ion-token, then press R");
        return;
    }
    Token.TrimStartAndEndInline();
    Terrain = GetWorld()->SpawnActor<ACesium3DTileset>();
    Terrain->SetGeoreference(Geo);
    Terrain->SetCreatePhysicsMeshes(false);
    Terrain->SetTilesetSource(ETilesetSource::FromCesiumIon);
    Terrain->SetIonAssetID(1);
    Terrain->SetIonAccessToken(Token);
    Terrain->SetMaximumScreenSpaceError(4.0);
    auto* Aerial = NewObject<UCesiumIonRasterOverlay>(Terrain, TEXT("MojaveAerial"));
    Aerial->MaterialLayerKey = TEXT("Overlay0");
    Aerial->IonAssetID = 2;
    Aerial->IonAccessToken = Token;
    Terrain->AddInstanceComponent(Aerial);
    Aerial->RegisterComponent();
    Aerial->Activate(true);
    Terrain->SampleHeightMostDetailed({ Field },
        FCesiumSampleHeightMostDetailedCallback::CreateWeakLambda(this,
            [this, Field](ACesium3DTileset* Source, const TArray<FCesiumSampleHeightResult>& Samples,
                const TArray<FString>&) {
                if (Source != Terrain)
                    return;
                if (Samples.IsEmpty() || !Samples[0].SampleSuccess) {
                    TerrainError = TEXT("Check Cesium access, then press R");
                    return;
                }
                GroundTarget = Samples[0].LongitudeLatitudeHeight.Z - Field.Z;
                HasGround = true;
                UE_LOG(LogTemp, Display, TEXT("Mojave ellipsoid height %.3f m, visual offset %.3f m"),
                    Field.Z + GroundTarget, GroundTarget);
            }));
}

void AJetGameMode::StopFlight()
{
    Worker.Reset();
    if (EngineSound)
        EngineSound->Stop();
    if (Turbine)
        Turbine->ResetAudio();
}

void AJetGameMode::EndPlay(const EEndPlayReason::Type Reason)
{
    StopFlight();
    Super::EndPlay(Reason);
}

void AJetGameMode::RestartFlight()
{
    StopFlight();
    Frame = {};
    HasFrame = false;
    CameraOffset = FVector::ZeroVector;
    CameraRig.Reset();
    CameraView = FJetCamera::Horizon;
    LastReport = FPlatformTime::Seconds();
    Frames = 0;
    Shot = 0;
    LastReportSim = 0;
    LastCapture = ViewStarted = 0;
    Spool = AudioPhase = 0;
    Message = TEXT("Preparing ArduPlane");
    if (Jet)
        Jet->SetVisibility(false);
    ReviewReady = false;
    Worker = MakeShared<FJetWorker>(Runtime, !CapturePath.IsEmpty());
    Worker->Start();
}

void AJetGameMode::UpdateEngineSound()
{
    constexpr int32 Rate = 24000;
    if (!EngineSound) {
        Turbine = NewObject<USoundWaveProcedural>(this);
        Turbine->SetSampleRate(Rate);
        Turbine->NumChannels = 1;
        Turbine->Duration = INDEFINITELY_LOOPING_DURATION;
        EngineSound = NewObject<UAudioComponent>(this);
        EngineSound->bAutoActivate = false;
        EngineSound->SetSound(Turbine);
        EngineSound->RegisterComponent();
    }
    const int32 Needed = FMath::Clamp(Rate / 5 - Turbine->GetAvailableAudioByteCount() / 2, 0, Rate / 5);
    if (Needed) {
        TArray<int16> PCM;
        PCM.Reserve(Needed);
        for (int32 I = 0; I < Needed; ++I) {
            Spool += (Frame.spool_speed - Spool) * 0.001;
            AudioPhase = FMath::Fmod(AudioPhase + 2 * PI * (96 + 240 * Spool) / Rate, 2 * PI);
            const double T = AudioPhase;
            const double Sample = 0.27 * FMath::Sin(T) + 0.12 * FMath::Sin(3 * T)
                + 0.065 * FMath::Sin(9 * T) + 0.34 * (FMath::FRand() - 0.5);
            PCM.Add(static_cast<int16>(Sample * (1800 + 5600 * Spool)));
        }
        Turbine->QueueAudio(reinterpret_cast<const uint8*>(PCM.GetData()), Needed * sizeof(int16));
    }
    if (!EngineSound->IsPlaying())
        EngineSound->Play();
}

void AJetGameMode::Tick(float Delta)
{
    Super::Tick(Delta);
    auto* Player = GetWorld()->GetFirstPlayerController();
    if (!Player || !Camera || !Jet)
        return;
    if (CapturePath.IsEmpty() && Player->WasInputKeyJustPressed(EKeys::C)) {
        CameraView = (CameraView + 1) % FJetCamera::Count;
        UE_LOG(LogTemp, Display, TEXT("RCJET view=%d"), CameraView);
    }
    if (Player->WasInputKeyJustPressed(EKeys::R))
        RestartFlight();
    if (!Worker)
        return;
    if (Player->GetViewTarget() != Camera)
        Player->SetViewTarget(Camera);
    FString Failure;
    if (!Worker->Read(Frame, Failure)) {
        if (!Failure.IsEmpty()) {
            Message = Failure + TEXT("   /   R to retry");
            StopFlight();
        }
        return;
    }
    const double LiveSeconds = Frame.status[3] * Frame.dt;
    const auto LiveTick = Frame.tick;
    const bool Review = !CapturePath.IsEmpty();
    const auto Shots = ReviewShots(Aerobatics);
    if (Review && !RestartPending && ReviewReady && Shot < Shots.Num()
        && Worker->ReviewFrame(Shot, Frame)) {
        CameraView = Shots[Shot].Camera;
        if (!ViewStarted)
            ViewStarted = LiveSeconds;
    }
    if (!HasField)
        SetupField();
    else if (!HasFrame && !TerrainError.IsEmpty())
        LoadTerrain();
    if (!Geo)
        return;
    const double* P = Frame.world_pos;
    FQuat EcefAtt(P[0], P[1], P[2], P[3]);
    FVector Ecef(P[4], P[5], P[6]);
    const FVector Local = Geo->TransformEarthCenteredEarthFixedPositionToUnreal(Ecef);
    const FVector Up
        = Geo->TransformEarthCenteredEarthFixedDirectionToUnreal(EcefAtt.RotateVector(FVector::UpVector))
              .GetSafeNormal();
    const FVector Forward = Geo->TransformEarthCenteredEarthFixedDirectionToUnreal(
                                   EcefAtt.RotateVector(FVector::ForwardVector))
                                .GetSafeNormal();
    const FQuat Rot = FRotationMatrix::MakeFromXZ(Forward, Up).ToQuat();
    Attitude = Geo->TransformUnrealRotatorToEastSouthUp(Rot.Rotator(), Local);
    Height = Geo->TransformUnrealPositionToLongitudeLatitudeHeight(Local).Z - Frame.site[2];
    GroundOffset = FMath::FInterpTo(GroundOffset, GroundTarget, double(Delta), 3.0);
    const FVector Position = Local + FVector(0, 0, 100 * GroundOffset);
    Jet->SetWorldLocationAndRotation(Position, Rot);
    Jet->SetVisibility(CameraView != FJetCamera::FPV);
    if (!HasFrame) {
        const auto Back = Geo->TransformUnrealPositionToEarthCenteredEarthFixed(Local);
        UE_LOG(LogTemp, Display,
            TEXT("Field %.7f %.7f | ECEF roundtrip %.9f m | height %.2f m | heading %.2f"), Frame.site[0],
            Frame.site[1], (Back - Ecef).Size(), Height, FRotator::ClampAxis(Attitude.Yaw + 90.0));
        HasFrame = true;
    }
    // Exercise a real inverted MANUAL restart before capturing the fresh session.
    if (RestartPending && LiveSeconds > (Aerobatics ? 14.7 : 2.0)) {
        RestartPending = false;
        UE_LOG(LogTemp, Display, TEXT("RCJET restart tick=%llu mode=%.0f bank=%.2f"),
            static_cast<unsigned long long>(Frame.tick), Frame.flight_mode[1], Attitude.Roll);
        RestartFlight();
        return;
    }
    auto* Lens = Camera->GetCameraComponent();
    Lens->SetFieldOfView(CameraView == FJetCamera::FPV ? 90.f : 58.f);
    if (Review && !Aerobatics) {
        // Preserve the original five scenic angles in the baseline flyby.
        const bool SunView = Shot == 2, LookingDown = Shot == 3;
        const double Azimuth = Shot == 0 ? 27 : Shot == 1 ? -26 : LookingDown ? -30 : 5;
        const FVector Behind = SunView ? -ToSun.GetSafeNormal2D().RotateAngleAxis(-9, FVector::UpVector)
                                       : -Forward.RotateAngleAxis(Azimuth, FVector::UpVector);
        const FVector Goal = Behind * (SunView ? 532 : 574)
            + FVector(0, 0, SunView ? 61 : LookingDown ? 402 : 156);
        if (CameraOffset.IsNearlyZero() || !Frame.status[2])
            CameraOffset = Goal;
        CameraOffset = FMath::VInterpTo(CameraOffset, Goal, Delta, 6.5f);
        const FVector Eye = Position + CameraOffset;
        FRotator View = (Position - Behind * 72
            + FVector(0, 0, SunView ? 65 : LookingDown ? 0 : 31) - Eye).Rotation();
        View.Roll = Attitude.Roll * 0.13;
        Camera->SetActorLocationAndRotation(Eye, View);
    } else {
        const auto View = CameraRig.Pose(CameraView, Position, Rot, Delta);
        Camera->SetActorLocationAndRotation(View.GetLocation(), View.GetRotation());
    }
    if (!Frame.status[2])
        return;
    if (!TerrainError.IsEmpty())
        Message = TerrainError;
    else if (Terrain && HasGround)
        Message.Empty();
    else if (Terrain && Message == TEXT("Preparing ArduPlane"))
        Message = TEXT("Loading Mojave terrain");
    if (Review && !ReviewReady) {
        if (!Terrain || !HasGround || Terrain->GetLoadProgress() < 100.f
            || FMath::Abs(GroundOffset - GroundTarget) > 0.1)
            return;
        TArray<double> Times;
        for (const auto& Target : Shots)
            Times.Add(Target.Seconds);
        Worker->BeginReview(MoveTemp(Times));
        ReviewReady = true;
    }
    if (Height <= 0.85) {
        Message = TEXT("Ground contact   /   R to restart");
        StopFlight();
        return;
    }
    UpdateEngineSound();
    const double Now = FPlatformTime::Seconds();
    if (!Frames && !LastReportSim) {
        LastReport = Now;
        LastReportSim = LiveSeconds;
    }
    ++Frames;
    if (Now - LastReport > 5.0) {
        double LatePercent = 0, InputAgeMs = 0;
        Worker->Report(LatePercent, InputAgeMs);
        UE_LOG(LogTemp, Display,
            TEXT(
                "RCJET tick=%llu fps=%.1f realtime=%.4f tiles=%.1f late_pct=%.3f input_to_frame_ms=%.2f"),
            static_cast<unsigned long long>(LiveTick), Frames / (Now - LastReport),
            (LiveSeconds - LastReportSim) / (Now - LastReport),
            Terrain ? Terrain->GetLoadProgress() : 0.f, LatePercent, InputAgeMs);
        Frames = 0;
        LastReport = Now;
        LastReportSim = LiveSeconds;
    }
    if (Review && !RestartPending)
        Capture(LiveSeconds);
}

void AJetGameMode::Capture(double Seconds)
{
    const auto Shots = ReviewShots(Aerobatics);
    ShowInstruments = Aerobatics || Shot >= Shots.Num() - 1;
    if (Shot == Shots.Num()) {
        if (Seconds - LastCapture > 1.5)
            FPlatformMisc::RequestExit(false);
        return;
    }
    if (!HasGround || !Terrain || Terrain->GetLoadProgress() < 99.0f
        || FMath::Abs(GroundOffset - GroundTarget) > 0.1 || !ViewStarted
        || Seconds - LastCapture < 2.0 || Seconds - ViewStarted < 1.0
        || FScreenshotRequest::IsScreenshotRequested())
        return;
    FScreenshotRequest::RequestScreenshot(
        CapturePath / (FString(Shots[Shot].Name) + TEXT(".png")), true, false);
    UE_LOG(LogTemp, Display,
        TEXT("RCJET capture %s tick=%llu bank=%.2f height=%.2f tiles=%.1f mode=%.0f "
             "requested=%.0f pending=%.0f view=%d valid=%.0f fov=%.0f camera_roll=%.2f"),
        Shots[Shot].Name, static_cast<unsigned long long>(Frame.tick), Attitude.Roll, Height,
        Terrain->GetLoadProgress(), Frame.flight_mode[1], Frame.flight_mode[0], Frame.flight_mode[2],
        CameraView, Frame.aero_valid, Camera->GetCameraComponent()->FieldOfView, Camera->GetActorRotation().Roll);
    ViewStarted = 0;
    LastCapture = Seconds;
    ++Shot;
}
