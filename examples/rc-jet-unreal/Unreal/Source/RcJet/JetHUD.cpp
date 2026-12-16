#include "JetGameMode.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/World.h"

// Keep the centre of the chase view unobstructed. Use the aircraft's local
// horizon for the instrument, independently of the damped camera roll.
void AJetHUD::DrawHUD()
{
    Super::DrawHUD();
    auto* Mode = GetWorld()->GetAuthGameMode<AJetGameMode>();
    if (!Mode || !Canvas)
        return;
    const float Width = Canvas->SizeX, Height = Canvas->SizeY;
    const float S = FMath::Min(Width / 1600.f, Height / 900.f);
    const FLinearColor Paper(0.95f, 0.97f, 0.99f), Muted(0.54f, 0.64f, 0.7f);
    const FLinearColor Orange(1.0f, 0.38f, 0.055f), Dark(0.005f, 0.014f, 0.026f, 0.82f);
    auto Label = [&](const FString& Text, float X, float Y, float Scale, FLinearColor Color) {
        float W, H;
        UFont* Font = GEngine->GetMediumFont();
        GetTextSize(Text, W, H, Font, Scale * S);
        DrawText(Text, Color, X - W * 0.5f, Y - H * 0.5f, Font, Scale * S);
    };
    if (Mode->USGS) {
        DrawRect(Dark, Width - 232 * S, Height - 32 * S, 232 * S, 32 * S);
        Label(TEXT("USGS  /  The National Map"), Width - 116 * S, Height - 16 * S, 1.0f, Paper);
    }
    if (!Mode->Message.IsEmpty()) {
        float W, H;
        GetTextSize(Mode->Message, W, H, GEngine->GetMediumFont(), 1.1f * S);
        DrawRect(Dark, (Width - W) * 0.5f - 20 * S, 48 * S, W + 40 * S, H + 24 * S);
        Label(Mode->Message, Width * 0.5f, 60 * S + H * 0.5f, 1.1f, Paper);
    }
    if (!Mode->ShowInstruments || !Mode->Frame.status[2])
        return;
    const auto& F = Mode->Frame;
    const float X = Width * 0.5f, Y = Height - 98 * S;
    DrawRect(Dark, X - 394 * S, Y - 44 * S, 788 * S, 88 * S);
    DrawRect(Orange, X - 394 * S, Y - 44 * S, 3 * S, 88 * S);
    auto FlightMode = [](double Id) {
        switch (static_cast<int32>(Id)) {
        case 0: return TEXT("MANUAL");
        case 4: return TEXT("ACRO");
        case 5: return TEXT("FBWA");
        default: return TEXT("WAIT");
        }
    };
    // Keep the confirmed mode visible during ArduPlane's switch debounce.
    Label(TEXT("F6   MODE"), X - 327 * S, Y - 19 * S, 1.02f, Muted);
    Label(FlightMode(F.flight_mode[1]), X - 327 * S, Y + 10 * S, 1.55f, Orange);
    static const TCHAR* Views[] = { TEXT("HORIZON"), TEXT("AIRCRAFT"), TEXT("FPV") };
    static_assert(UE_ARRAY_COUNT(Views) == FJetCamera::Count);
    Label(TEXT("C   VIEW"), X + 327 * S, Y - 19 * S, 1.02f, Muted);
    Label(Views[Mode->CameraView], X + 327 * S, Y + 10 * S, 1.32f, Paper);
    auto Readout = [&](float Offset, const TCHAR* Name, const FString& Value) {
        Label(Name, X + Offset * S, Y - 19 * S, 1.02f, Muted);
        Label(Value, X + Offset * S, Y + 10 * S, 1.52f, Paper);
    };
    Readout(-208, TEXT("TAS   M/S"), FString::Printf(TEXT("%.1f"), F.airspeed));
    Readout(-104, TEXT("AGL   M"), FString::Printf(TEXT("%.0f"), Mode->Height));
    Readout(104, TEXT("HDG   DEG"),
        FString::Printf(TEXT("%03d"),
            static_cast<int32>(FMath::RoundToInt(FRotator::ClampAxis(Mode->Attitude.Yaw + 90.0)) % 360)));
    Readout(208, TEXT("THR   %"), FString::Printf(TEXT("%.0f"), 100 * F.pilot[2]));
    const auto Bank = FMath::DegreesToRadians(-Mode->Attitude.Roll);
    const float Pitch = FMath::Clamp(float(Mode->Attitude.Pitch), -20.f, 20.f);
    auto Point = [&](float L, float U) {
        return FVector2D(X + S * (L * FMath::Cos(Bank) - U * FMath::Sin(Bank)),
            Y + S * (L * FMath::Sin(Bank) + U * FMath::Cos(Bank)));
    };
    for (int32 I = -2; I <= 2; ++I) {
        const float Radius = I == 0 ? 32 : 9;
        auto A = Point(-Radius, Pitch + I * 9), B = Point(Radius, Pitch + I * 9);
        const FLinearColor Sky(0.32f, 0.72f, 0.97f);
        const FLinearColor Ground(0.9f, 0.5f, 0.26f);
        DrawLine(A.X, A.Y, B.X, B.Y, I == 0 ? Paper : I < 0 ? Sky : Ground, S);
    }
    DrawLine(X - 18 * S, Y, X - 5 * S, Y, Orange, 3 * S);
    DrawLine(X + 5 * S, Y, X + 18 * S, Y, Orange, 3 * S);
    DrawRect(Orange, X - 1.8f * S, Y - 1.8f * S, 3.6f * S, 3.6f * S);
    DrawRect(Orange, X + 168 * S, Y + 32 * S, 80 * S * float(F.pilot[2]), 2 * S);
    if (F.flight_mode[2] || !F.aero_valid) {
        DrawRect(Dark, X - 394 * S, Y - 86 * S, 788 * S, 36 * S);
        if (F.flight_mode[2])
            Label(FString::Printf(TEXT("SWITCHING TO %s"), FlightMode(F.flight_mode[0])),
                X - 236 * S, Y - 68 * S, 1.15f, Paper);
        if (!F.aero_valid)
            Label(TEXT("OUTSIDE AERO MODEL"), X + 228 * S, Y - 68 * S, 1.15f, Orange);
    }
}
