<script>
document.getElementById("gpaForm").addEventListener("submit", async function(e) {
    e.preventDefault();

    const data = {
        gender: document.getElementById("gender").value,
        country: document.getElementById("country").value,
        university_year: Number(document.getElementById("university_year").value),
        study_hours_per_day: Number(document.getElementById("study_hours_per_day").value),
        assignment_score: Number(document.getElementById("assignment_score").value),
        final_exam_score: Number(document.getElementById("final_exam_score").value),
        sleep_hours: Number(document.getElementById("sleep_hours").value),
        mental_stress_level: Number(document.getElementById("mental_stress_level").value),
        total_screen_time: Number(document.getElementById("total_screen_time").value),
        exam_preparation_days: Number(document.getElementById("exam_preparation_days").value),
        exercise_hours_per_week: Number(document.getElementById("exercise_hours_per_week").value),
        extracurricular_hours_per_week: Number(document.getElementById("extracurricular_hours_per_week").value),
        score_efficiency: Number(document.getElementById("study_intensity").value)
    };

    document.getElementById("result").innerText = "Predicting...";

    try {
        const res = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const result = await res.json();

        if (result.success) {
            document.getElementById("result").innerText =
                "🎓 Predicted GPA: " + result.predicted_gpa;
        } else {
            document.getElementById("result").innerText =
                "❌ Error: " + result.error;
        }

    } catch (err) {
        document.getElementById("result").innerText =
            "❌ Server not responding";
    }
    
});
</script>
