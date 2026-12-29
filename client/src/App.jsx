import { useEffect, useState } from "react";
import Dashboard from "./pages/Dashboard";
import Login from "./pages/Login";
import Result from "./pages/Result";
import Upload from "./pages/Upload";
import History from "./pages/History";
import Register from "./pages/Register";
import api from "./services/api";


function App() {
  const [isLoggedIn, setIsLoggedIn] = useState(() =>
    Boolean(localStorage.getItem("token"))
  );
  const [view, setView] = useState("dashboard");
  const [latestAnalysis, setLatestAnalysis] = useState(null);
  const [latestPreview, setLatestPreview] = useState("");

  const [authScreen, setAuthScreen] = useState("login");

  const handleLogout = () => {
    localStorage.removeItem("token");
    setIsLoggedIn(false);
    setView("dashboard");
    setLatestAnalysis(null);
    setLatestPreview("");
  };

  const handleUploadComplete = (analysis, preview) => {
    setLatestAnalysis(analysis);
    setLatestPreview(preview);
    setView("result");
  };

  const handleViewHistoryResult = async (analysis) => {
    try {
      const token = localStorage.getItem("token");

      const response = await api.get(
        `/images/${analysis._id}/image`,
        {
          headers: {
            Authorization: `Bearer ${token}`,
          },
          responseType: "blob",
        }
      );

      const previewUrl = URL.createObjectURL(response.data);

      setLatestAnalysis(analysis);
      setLatestPreview(previewUrl);
      setView("result");

    } catch (error) {
      console.error("Failed to load result image:", error);
      alert("Unable to load the stored image. Please try again.");
    }
  };

  useEffect(() => {
    return () => {
      if (latestPreview?.startsWith("blob:")) {
        URL.revokeObjectURL(latestPreview);
      }
    };
  }, [latestPreview]);

  if (!isLoggedIn) {
    return authScreen === "register" ? (
      <Register onGoLogin={() => setAuthScreen("login")} />
    ) : (
      <Login
        onLogin={() => setIsLoggedIn(true)}
        onRegister={() => setAuthScreen("register")}
      />
    );
  }

  if (view === "upload") {
    return (
      <Upload
        onBack={() => setView("dashboard")}
        onUploadComplete={handleUploadComplete}
      />
    );
  }

  if (view === "result") {
    return (
      <Result
        analysis={latestAnalysis}
        imagePreview={latestPreview}
        onBack={() => setView("dashboard")}
        onAnalyzeAgain={() => setView("upload")}
      />
    );
  }

  if (view === "history") {
    return (
      <History
        onBack={() => setView("dashboard")}
        onViewResult={handleViewHistoryResult}
      />
    );
  }

  return <Dashboard onLogout={handleLogout} onNavigate={setView} />;


}

export default App;