// The component that shows a finished transcription.
import ResultView from "./result-view";

// Next.js gives us the job id from the URL (/result/<jobId>).
type ResultPageProps = {
  params: Promise<{ jobId: string }>;
};

// A server component: it only reads the id and hands it to the result view.
export default async function ResultPage({ params }: ResultPageProps) {
  // Wait for the URL params.
  const { jobId } = await params;
  // Show the result view for this job.
  return <ResultView jobId={jobId} />;
}
