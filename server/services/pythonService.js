import axios from "axios";
import FormData from "form-data";
import fs from "fs";



const PYTHON_API = "http://127.0.0.1:8000";

export const checkPythonEngine = async () => {
    try {

        const response = await axios.get(
            `${PYTHON_API}/health`
        );

        return response.data;

    } catch (error) {

        throw new Error("Python Engine Not Running");

    }
};


// Turn low-level axios errors into messages that are useful on screen.
const toEngineError = (error) => {

    if (error.response) {

        const detail =
            error.response.data?.message ??
            error.response.data?.detail;

        const text =
            typeof detail === "string"
                ? detail
                : detail
                    ? JSON.stringify(detail)
                    : "";

        return new Error(
            `Analysis engine error (${error.response.status})` +
            (text ? `: ${text}` : "")
        );
    }

    if (
        error.code === "ECONNREFUSED" ||
        error.code === "ECONNRESET"
    ) {

        return new Error(
            "Analysis engine is not running. Start the Python engine " +
            "on port 8000 and try again."
        );
    }

    if (
        error.code === "ECONNABORTED" ||
        error.code === "ETIMEDOUT"
    ) {

        return new Error(
            "Analysis engine timed out. Please try again."
        );
    }

    return error;
};


// The Python engine can answer HTTP 200 with {success:false, message}
// (unreadable / invalid image). Without this check Node saved an empty
// report and the Result page showed blank values with a Trust Score of 85.
const postToEngine = async (endpoint, formData, timeout) => {

    let response;

    try {

        response = await axios.post(
            `${PYTHON_API}${endpoint}`,
            formData,
            {
                headers: formData.getHeaders(),
                timeout,
            }
        );

    } catch (error) {

        throw toEngineError(error);
    }

    if (!response.data || response.data.success !== true) {

        throw new Error(
            response.data?.message ||
            "Analysis engine returned an invalid response."
        );
    }

    return response.data;
};


export const sendImageToPython = async (imagePath, category) => {

    const formData = new FormData();

    formData.append(
        "image",
        fs.createReadStream(imagePath)
    );

    formData.append(
        "category",
        category
    );

    return postToEngine("/analyze-image", formData, 120000);

};


export const sendImageForDeepScan = async (imagePath, finalAnalysis) => {

    const formData = new FormData();

    formData.append(
        "image",
        fs.createReadStream(imagePath)
    );

    if (finalAnalysis) {

        formData.append(
            "final_analysis",
            JSON.stringify(finalAnalysis)
        );
    }

    return postToEngine("/deep-scan", formData, 300000);

};
