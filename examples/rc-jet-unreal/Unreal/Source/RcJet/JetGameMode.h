#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "GameFramework/HUD.h"
#include "flight.h"
#include "JetCamera.h"
#include "JetGameMode.generated.h"

class ACesiumGeoreference;
class ACesium3DTileset;
class ACameraActor;
class UProceduralMeshComponent;
class UAudioComponent;
class USoundWaveProcedural;
class FJetWorker;

UCLASS()
class AJetGameMode : public AGameModeBase {
    GENERATED_BODY()
public:
    AJetGameMode();
    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
    virtual void Tick(float DeltaTime) override;
    RcJetFrame Frame {};
    FRotator Attitude {};
    double Height = 0;
    FString Message;
    bool ShowInstruments = true, USGS = false, Aerobatics = false;
    int32 CameraView = FJetCamera::Horizon;

private:
    void RestartFlight();
    void SetupField();
    void LoadTerrain();
    void UpdateEngineSound();
    void Capture(double Seconds);
    bool LoadJet();
    void StopFlight();
    TSharedPtr<FJetWorker> Worker;
    UPROPERTY() TObjectPtr<ACesiumGeoreference> Geo;
    UPROPERTY() TObjectPtr<ACesium3DTileset> Terrain;
    UPROPERTY() TObjectPtr<ACameraActor> Camera;
    UPROPERTY() TObjectPtr<UProceduralMeshComponent> Jet;
    UPROPERTY() TObjectPtr<UAudioComponent> EngineSound;
    UPROPERTY() TObjectPtr<USoundWaveProcedural> Turbine;
    FString Runtime, CapturePath, TerrainError;
    FVector ToSun = FVector::ZeroVector;
    FJetCamera CameraRig;
    FVector CameraOffset = FVector::ZeroVector;
    double GroundOffset = 0, GroundTarget = 0, AudioPhase = 0, Spool = 0;
    double LastCapture = 0, LastReport = 0, LastReportSim = 0;
    bool RestartPending = false, ReviewReady = false;
    double ViewStarted = 0;
    int32 Shot = 0, Frames = 0;
    bool HasField = false, HasGround = false, HasFrame = false;
};

UCLASS()
class AJetHUD : public AHUD {
    GENERATED_BODY()
public:
    virtual void DrawHUD() override;
};
