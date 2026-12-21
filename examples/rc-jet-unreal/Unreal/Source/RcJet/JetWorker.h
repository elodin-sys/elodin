#pragma once
#include "CoreMinimal.h"
#include "HAL/Runnable.h"
#include "HAL/RunnableThread.h"
#include "flight.h"

// No UObjects are accessed from this thread. The renderer copies two complete
// poses under a short lock. Neither sockets nor model stepping hold the lock.
class FJetWorker final : public FRunnable {
public:
    FJetWorker(const FString& Path, bool Review)
        : WaitingForScene(Review)
        , Runtime(Path)
    {
    }
    // Store one exact simulation pose per requested time. A slow tile load
    // or screenshot on the render side can span several camera targets.
    void BeginReview(TArray<double> Times)
    {
        FScopeLock Lock(&Mutex);
        ReviewTimes = MoveTemp(Times);
        ReviewFrames.Reserve(ReviewTimes.Num());
        WaitingForScene.Store(false);
    }
    bool ReviewFrame(int32 Index, RcJetFrame& Out)
    {
        FScopeLock Lock(&Mutex);
        if (!ReviewFrames.IsValidIndex(Index))
            return false;
        Out = ReviewFrames[Index];
        return true;
    }

    void Start()
    {
        Thread.Reset(FRunnableThread::Create(this, TEXT("ElodinFlight"), 4 * 1024 * 1024));
        if (!Thread) {
            FScopeLock Lock(&Mutex);
            Failure = TEXT("Could not start simulation thread");
        }
    }
    ~FJetWorker() override
    {
        Stop();
        if (Thread)
            Thread->WaitForCompletion();
    }
    void Stop() override { Stopping.Store(true); }

    uint32 Run() override
    {
        auto* Flight = rcjet_open(TCHAR_TO_UTF8(*Runtime), nullptr, nullptr);
        if (!Flight) {
            Fail();
            return 1;
        }
        double Deadline = 0;
        while (!Stopping.Load()) {
            RcJetFrame Next {};
            if (!rcjet_step(Flight, &Next)) {
                Fail();
                break;
            }
            const double Now = FPlatformTime::Seconds();
            {
                FScopeLock Lock(&Mutex);
                if (Next.status[2]) {
                    ++Steps;
                    const int32 Index = ReviewFrames.Num();
                    if (ReviewTimes.IsValidIndex(Index)
                        && Next.status[3] >= FMath::RoundToInt(ReviewTimes[Index] / Next.dt))
                        ReviewFrames.Add(Next);
                    if (Deadline && Now - Deadline > Next.dt)
                        ++Late;
                    if (Current.status[2]
                        && FMemory::Memcmp(Next.pilot, Current.pilot, sizeof(Next.pilot)) && !Changed)
                        Changed = Now;
                }
                Prior = Current;
                Current = Next;
                Published = Now;
            }
            if (!Next.status[2])
                continue; // Lockstep trim lead-in, before control is live.
            // A review starts with the first loaded view. Only this pre-roll
            // waits. Once started, no renderer or streaming state gates a step.
            if (!Deadline && WaitingForScene.Load()) {
                while (WaitingForScene.Load() && !Stopping.Load())
                    FPlatformProcess::SleepNoStats(0.01f);
                Deadline = FPlatformTime::Seconds();
                continue;
            }
            if (!Deadline || Now - Deadline > 0.10)
                Deadline = Now;
            Deadline += Next.dt;
            if (Deadline > Now)
                FPlatformProcess::SleepNoStats(static_cast<float>(Deadline - Now));
        }
        rcjet_close(Flight);
        return 0;
    }

    bool Read(RcJetFrame& Out, FString& Error)
    {
        RcJetFrame A, B;
        double Time;
        {
            FScopeLock Lock(&Mutex);
            Error = Failure;
            if (!Published || !Error.IsEmpty())
                return false;
            if (Changed) {
                WorstAge = FMath::Max(WorstAge, FPlatformTime::Seconds() - Changed);
                Changed = 0;
            }
            A = Prior;
            B = Current;
            Time = Published;
        }
        Out = B;
        if (!A.dt || !A.status[2])
            return true;
        const double Alpha = FMath::Clamp((FPlatformTime::Seconds() - Time) / B.dt, 0.0, 1.0);
        for (int32 I = 4; I < 7; ++I)
            Out.world_pos[I] = FMath::Lerp(A.world_pos[I], B.world_pos[I], Alpha);
        auto Q = [](const double* P) { return FQuat(P[0], P[1], P[2], P[3]); };
        const FQuat R = FQuat::Slerp(Q(A.world_pos), Q(B.world_pos), Alpha);
        Out.world_pos[0] = R.X;
        Out.world_pos[1] = R.Y;
        Out.world_pos[2] = R.Z;
        Out.world_pos[3] = R.W;
        return true;
    }

    // Deadline misses exceed one simulation period. Age starts at the first
    // changed pilot sample since the previous render read, after device polling.
    void Report(double& LatePercent, double& InputAgeMs)
    {
        FScopeLock Lock(&Mutex);
        LatePercent = Steps ? 100.0 * Late / Steps : 0.0;
        InputAgeMs = 1000 * WorstAge;
        Steps = Late = 0;
        WorstAge = 0;
    }

private:
    int32 Steps = 0, Late = 0;
    double Changed = 0, WorstAge = 0;
    void Fail()
    {
        FScopeLock Lock(&Mutex);
        Failure = UTF8_TO_TCHAR(rcjet_error());
    }
    TUniquePtr<FRunnableThread> Thread;
    TAtomic<bool> Stopping { false }, WaitingForScene;
    FCriticalSection Mutex;
    FString Runtime, Failure;
    TArray<double> ReviewTimes;
    TArray<RcJetFrame> ReviewFrames;
    RcJetFrame Prior {}, Current {};
    double Published = 0;
};
