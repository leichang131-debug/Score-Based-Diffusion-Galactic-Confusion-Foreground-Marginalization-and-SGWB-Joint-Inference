const fs=require('fs'),vm=require('vm')
const js=fs.readFileSync('schedule.html','utf8').split('<script>')[1].split('</script>')[0]
const data=JSON.parse(fs.readFileSync('planning.json')).cases
const nodes={}
const cases=vm.runInNewContext(js+';cases.map(row=>calc(...row))',{document:{getElementById:id=>nodes[id]??={style:{},value:"0"}}})
for(const [i,k] of ['review87','review_intermediate','review_90','two_seed_controls','two_seed_90','balanced_laws'].entries()){
 if(data[k].latest_start_Beijing.slice(0,16).replace('T',' ')!==cases[i].latest||Math.abs(data[k].days-cases[i].w)>1e-8||Math.abs(data[k].required_aggregate_if_time_left-cases[i].need)>1e-7)throw Error(k)
}
if(!nodes.lo.textContent.includes("5.00") || !nodes.o.style.width.endsWith("%"))throw Error("overhead")
nodes.i6.value=""
nodes.case.oninput()
if(nodes.bar.style.display!=="none")throw Error("Missing throughput was accepted")
console.log("Six schedules agree in duration, throughput and latest start minute. Empty rate rejected.")
