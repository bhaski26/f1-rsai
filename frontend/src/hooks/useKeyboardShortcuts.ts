import { useEffect } from "react";

interface PlaybackShortcuts {
  onPrev: () => void;
  onNext: () => void;
  onTogglePlay: () => void;
  onLatest: () => void;
}

export function useKeyboardShortcuts({
  onPrev,
  onNext,
  onTogglePlay,
  onLatest,
}: PlaybackShortcuts) {
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === "INPUT" ||
        tag === "SELECT" ||
        tag === "TEXTAREA" ||
        tag === "BUTTON" ||
        target?.isContentEditable
      ) {
        return;
      }

      if (event.key === "ArrowLeft") {
        event.preventDefault();
        onPrev();
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        onNext();
      } else if (event.key === " ") {
        event.preventDefault();
        onTogglePlay();
      } else if (event.key === "End") {
        event.preventDefault();
        onLatest();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onPrev, onNext, onTogglePlay, onLatest]);
}
