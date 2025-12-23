import axios from "axios";

export const predictImage = async (file) => {
  const formData = new FormData();
  formData.append("file", file);

  const response = await axios.post("http://localhost:5000/predict", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return response.data;
};
