let gpaChart;
let radarChart;

document.getElementById("themeBtn").onclick = () => {
    document.body.classList.toggle("dark");
};

document.getElementById("predictionForm").addEventListener("submit", async function(e){

    e.preventDefault();

    const data = {
        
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
        
    };

    try{

        const response = await fetch("/predict",{
            method:"POST",
            headers:{
                "Content-Type":"application/json"
            },
            body:JSON.stringify(data)
        });

        const result = await response.json();

        if(!result.success){
            alert(result.error);
            return;
        }

        document.getElementById("gpaValue").innerHTML =
            result.predicted_gpa.toFixed(2);

        updateCharts(result.predicted_gpa,data);

    }
    catch(error){
        console.log(error);
    }

});

function updateCharts(gpa,data){

    if(gpaChart){
        gpaChart.destroy();
    }

    if(radarChart){
        radarChart.destroy();
    }

    gpaChart = new Chart(document.getElementById("gpaChart"),{

        type:"doughnut",

        data:{
            labels:["Predicted GPA","Remaining"],
            datasets:[{
                data:[
                    gpa,
                    4-gpa
                ],
                backgroundColor:[
                    "#2563eb",
                    "#dbeafe"
                ]
            }]
        },

        options:{
            responsive:true,
            plugins:{
                legend:{
                    position:"bottom"
                }
            }
        }

    });

    radarChart = new Chart(document.getElementById("radarChart"),{

        type:"radar",

        data:{
            labels:[
                "Study",
                "Sleep",
                "Exercise",
                "Stress",
                "Preparation",
                "Assignment"
            ],

            datasets:[{

                label:"Student Metrics",

                data:[
                    data.study_hours_per_day,
                    data.sleep_hours,
                    data.exercise_hours_per_week,
                    data.mental_stress_level,
                    data.exam_preparation_days,
                    data.assignment_score/10
                ],

                borderColor:"#2563eb",

                backgroundColor:"rgba(37,99,235,.2)",

                fill:true

            }]
        },

        options:{
            responsive:true,
            scales:{
                r:{
                    beginAtZero:true,
                    max:10
                }
            }
        }

    });

}