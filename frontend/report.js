import { Chart, DoughnutController, ArcElement, Tooltip } from 'chart.js';

Chart.register(DoughnutController, ArcElement, Tooltip);
const rows = JSON.parse(document.getElementById('verdict-counts').textContent);
document.getElementById('chart-frame').classList.remove('hidden');
new Chart(document.getElementById('verdict-chart'), {
    type: 'doughnut',
    data: {
        labels: rows.map(row => row.label),
        datasets: [{
            data: rows.map(row => row.number),
            backgroundColor: rows.map(row =>
                getComputedStyle(document.querySelector(`.evaluation .${row.label}`)).getPropertyValue('--tone').trim()
            ),
        }],
    },
    options: {
        cutout: '74%',
        animation: false,
        plugins: {
            tooltip: {
                callbacks: {
                    label: ({dataIndex}) => {
                        const row = rows[dataIndex];
                        return `${row.number} (${row.share}%)`;
                    },
                },
            },
        },
    },
});
