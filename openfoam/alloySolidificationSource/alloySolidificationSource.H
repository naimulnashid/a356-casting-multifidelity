/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | Custom A356 Non-Isothermal Solidification fvOption
     \\/     M anipulation  | (Two-Stage Primary Alpha-Al + Al-Si Eutectic)
\*---------------------------------------------------------------------------*/

#ifndef alloySolidificationSource_H
#define alloySolidificationSource_H

#include "fvMesh.H"
#include "volFields.H"
#include "cellSetOption.H"
#include "Enum.H"

namespace Foam
{
namespace fv
{

class alloySolidificationSource
:
    public fv::cellSetOption
{
public:

    enum thermoMode
    {
        mdThermo,
        mdLookup
    };

    static const Enum<thermoMode> thermoModeTypeNames_;

private:

    // Private Data
    scalar Tliq_;      // Liquidus temperature [K]
    scalar Teut_;      // Eutectic arrest temperature [K]
    scalar Tsol_;      // Solidus temperature [K]
    scalar fEut_;      // Liquid fraction remaining at eutectic start [-]
    scalar L_;         // Latent heat of fusion [J/kg]
    scalar relax_;     // Voller-Swaminathan under-relaxation factor [-]
    thermoMode mode_;  // Thermo lookup mode
    scalar rhoRef_;    // Reference density [kg/m^3]
    word TName_;       // Temperature field name
    word CpName_;      // Specific heat field name
    word UName_;       // Velocity field name
    word phiName_;     // Flux field name
    scalar Cu_;        // Mushy zone Darcy constant [kg/(m^3 s)]
    scalar q_;         // Small constant preventing division by zero [-]
    scalar beta_;      // Thermal expansion coefficient [1/K]

    //- Liquid fraction field (1 = liquid, 0 = solid)
    volScalarField alpha1_;

    //- Last time index updated
    label curTimeIndex_;

    //- Temperature difference for Boussinesq buoyancy [K]
    scalarField deltaT_;

    // Private Member Functions
    tmp<volScalarField> Cp() const;

    //- Target equilibrium liquid fraction f_l(T) for two-stage alloy freezing
    scalar fLiqTarget(const scalar T) const;

    //- Inverse liquidus-eutectic-solidus curve T*(f_l) and local slope df_l/dT
    void invCurve(const scalar fl, scalar& Tstar, scalar& dfdT) const;

    //- Update liquid fraction field via Voller-Swaminathan enthalpy update
    void update(const volScalarField& Cp);

    //- Apply energy equation latent-heat source term
    template<class RhoFieldType>
    void apply(const RhoFieldType& rho, fvMatrix<scalar>& eqn);

    alloySolidificationSource(const alloySolidificationSource&) = delete;
    void operator=(const alloySolidificationSource&) = delete;

public:

    TypeName("alloySolidificationSource");

    alloySolidificationSource
    (
        const word& sourceName,
        const word& modelType,
        const dictionary& dict,
        const fvMesh& mesh
    );

    virtual ~alloySolidificationSource() = default;

    // Energy equation
    virtual void addSup(fvMatrix<scalar>& eqn, const label fieldi);
    virtual void addSup(const volScalarField& rho, fvMatrix<scalar>& eqn, const label fieldi);

    // Momentum equation (Darcy mushy drag + Boussinesq buoyancy)
    virtual void addSup(fvMatrix<vector>& eqn, const label fieldi);
    virtual void addSup(const volScalarField& rho, fvMatrix<vector>& eqn, const label fieldi);

    // IO
    virtual bool read(const dictionary& dict);
};

} // End namespace fv
} // End namespace Foam

#ifdef NoRepository
    #include "alloySolidificationSourceTemplates.C"
#endif

#endif
