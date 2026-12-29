#pragma once
#include "CoreMinimal.h"

// Camera transforms use Unreal centimetres, with X forward, Y right and Z up.
// Only the horizon view needs state. The other views are rigid body mounts.
struct FJetCamera {
    enum { Horizon, Aircraft, FPV, Count };

    FVector Heading = FVector::ZeroVector;
    double Elevation = 0;

    void Reset() { Heading = FVector::ZeroVector; }

    FTransform Pose(int32 View, const FVector& Position, const FQuat& Body, double Delta)
    {
        if (View == FPV) {
            Reset();
            // Match rc-jet's fpv_cam offset in the aircraft frame.
            return FTransform(Body, Position + Body.RotateVector(FVector(120, 0, 10)));
        }
        FQuat Boom = Body;
        if (View == Aircraft) {
            Reset();
        } else {
            const FVector Forward = Body.GetAxisX();
            const FVector Flat(Forward.X, Forward.Y, 0);
            const double Horizontal = Flat.Size();
            const double Target = FMath::Clamp(FMath::Atan2(Forward.Z, Horizontal),
                -FMath::DegreesToRadians(65.0), FMath::DegreesToRadians(75.0));
            if (Heading.IsNearlyZero()) {
                Heading = Horizontal > 0.1 ? Flat / Horizontal : FVector::ForwardVector;
                Elevation = Target;
            } else {
                // At a vertical nose attitude, heading is undefined. Keep the
                // previous azimuth through the pole, then slew to the new course.
                const double Dt = FMath::Min(Delta, 0.1);
                const double Blend = 1.0 - FMath::Exp(-6.5 * Dt);
                if (Horizontal > 0.1) {
                    const double Angle = FMath::Atan2(FVector::CrossProduct(Heading, Flat).Z,
                        FVector::DotProduct(Heading, Flat));
                    const double MaxTurn = FMath::DegreesToRadians(150.0) * Dt;
                    Heading = FQuat(FVector::UpVector, FMath::Clamp(Blend * Angle, -MaxTurn, MaxTurn))
                                  .RotateVector(Heading).GetSafeNormal();
                }
                Elevation = FMath::Lerp(Elevation, Target, Blend);
            }
            const FVector Aim = Heading * FMath::Cos(Elevation) + FVector::UpVector * FMath::Sin(Elevation);
            Boom = FRotationMatrix::MakeFromXZ(Aim, FVector::UpVector).ToQuat();
        }

        // At knife edge the entire span must fit *above* the instrument strip.
        // Use a fixed boom so that rolling never pumps the zoom.
        const FVector Offset = View == Horizon ? FVector(-665, 0, 110) : FVector(-574, 0, 156);
        const FVector Target(72, 0, View == Horizon ? -19 : 31);
        const FVector Eye = Position + Boom.RotateVector(Offset);
        const FVector Aim = Position + Boom.RotateVector(Target) - Eye;
        FQuat Rot = FRotationMatrix::MakeFromXZ(Aim, Boom.GetAxisZ()).ToQuat();
        if (View == Horizon) {
            // A little wing-follow without an Euler jump at +/-180 degrees.
            Rot = FQuat(Rot.GetAxisX(), 0.13 * Body.GetAxisY().Z) * Rot;
        }
        return FTransform(Rot, Eye);
    }
};
