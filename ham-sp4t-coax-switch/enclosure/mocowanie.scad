// Marcin SQ5RIQ / https://marcinnoga75.blogspot.com

// TULEJKA x2 (góra i dół)
translate([100,0,0]) rotate([0,0,-90]) difference() {

//zewnetrzna  sciana + faza na dole
union() {
translate([0,0,2])
cylinder(d=75.2,h=20-4,center=true,$fn=360);
translate([0,0,-8])
cylinder(d2=75.2,d1=75.2-4,h=4,center=true,$fn=360);

}

// na przewod od sterowania
translate([0,64/2-0.5,0])
cylinder(d=7.5,h=20,center=true,$fn=72); // dziura na przewód
translate([0,64/2-4,0])      // otworzenie otworu
cube([5,5,20],center=true);  // bo za cienka sciana

translate([0,-4,0]) // przesuniecie osi przekaznika 
union() {           // wzgledem obudowy o 4mm

cylinder(d=64,h=20,center=true,$fn=360); // wewnetrzna sciana

rotate([0,0,45])
translate([0,64/2+0.9,8 ])
cube([4,2,5],center=true); // wciecie na wkret w przekazniku

rotate([0,0,-45]) 
translate([0,64/2+0.9,8])
cube([4,2,5],center=true); // wciecie na wkret w przekazniku
}

}

// MOCOWANIE / TRZYMANIE DOLNE ROZPREZNE 
rotate([180,0,0])
difference() {

union() {
difference() { //BODY

cylinder(d=85,h=10,center=true,$fn=360); // zewnetrzna
cylinder(d=75,h=10,center=true,$fn=360); // wewnetrzna
translate([30,0,0]) cube([40,40,20],center=true); 
//  przeciecie piersciena rozpreznego
}

translate([33,18,0])  //ucho 1
difference() {

cylinder(d=10,h=10,center=true,$fn=360);
cylinder(d=4,h=10,center=true,$fn=360); 
}

translate([33,-18,0]) //ucho 2
difference() {

cylinder(d=10,h=10,center=true,$fn=360);
cylinder(d=4,h=10,center=true,$fn=360); 
}

intersection() {     //podpora 1 / trzymanie od dołu przekaznika
translate([0,35,-5]) cylinder(d=20,h=25,$fn=360);
cylinder(d=75,h=30,center=true,$fn=360);
}

intersection() {     //podpora 2 / trzymanie od dołu przekaznika
translate([0,-35,-5]) cylinder(d=20,h=25,$fn=360);
cylinder(d=75,h=30,center=true,$fn=360);
}}

translate([0,0,-4]) {  //faza na calym modelu
difference() {
cylinder(d=90,h=2,center=true,$fn=360);
cylinder(d1=83,d2=85,h=2,center=true,$fn=360); }
}}
